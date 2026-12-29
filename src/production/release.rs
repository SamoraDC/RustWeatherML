//! Read only a reviewed, versioned bundle. No training invocation creates this directory.
//!
//! Digests bind the exact bytes consumed by this process. These consistency checks are
//! not a signature or a proof that an independent reviewer measured what the file states.
//! The producer of the review and its evidence remain a separate trust boundary.

use super::{
    forecast::{Forecast, DAYS, HORIZON, SCHEMA, SLOT},
    metrics::Metrics,
};
use crate::{
    clock::{hour_of, local_date, to_utc},
    models::bundle::Bundle,
    stations::STATIONS,
};
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Days, NaiveDate, Utc};
use ring::digest::{digest, SHA256};
use serde::Deserialize;
use std::{fs, path::Path};

pub struct Release {
    pub bundle: Bundle,
    pub metrics: Metrics,
    pub model_id: String,
}

/// Independent evaluation report. All percentage numbers are in percentage points.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Review {
    format: u32,
    bundle_sha256: String,
    metrics_sha256: String,
    reference_sha256: String,
    protocol_sha256: String,
    receipts_sha256: String,
    planned_keys_sha256: String,
    evaluated_keys_sha256: String,
    #[serde(deserialize_with = "plain_date")]
    holdout_start: NaiveDate,
    #[serde(deserialize_with = "plain_date")]
    holdout_end: NaiveDate,
    eligible: u64,
    verified_receipts: u64,
    missing: u64,
    family_size: usize,
    release_as_issued: bool,
    mae: Evidence,
    crps: Evidence,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    study_gain_percent: f64,
    winning_cities: usize,
    blocks: usize,
    winning_blocks: usize,
    negative_control_percent: f64,
    confirmation_gain_percent: f64,
    paired_lower_95_percent: f64,
    holm_p: f64,
}

fn plain_date<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<NaiveDate, D::Error> {
    let text = String::deserialize(d)?;
    let day: NaiveDate = text.parse().map_err(serde::de::Error::custom)?;
    if text != day.to_string() {
        return Err(serde::de::Error::custom("expected YYYY-MM-DD"));
    }
    Ok(day)
}

impl Evidence {
    fn validate(&self) -> Result<()> {
        ensure!(
            (0.5..=100.).contains(&self.study_gain_percent)
                && self.negative_control_percent.is_finite()
                && self.negative_control_percent <= 0.
                && self.winning_cities <= STATIONS.len()
                && 3 * self.winning_cities >= 2 * STATIONS.len()
                && self.blocks >= 2
                && self.winning_blocks <= self.blocks
                && 3 * (self.winning_blocks as u128) >= 2 * (self.blocks as u128),
            "missing exploratory evidence or failed negative control"
        );
        ensure!(
            self.paired_lower_95_percent > 0.
                && self.paired_lower_95_percent <= self.confirmation_gain_percent
                && self.confirmation_gain_percent <= 100.
                && (0.0..=0.05).contains(&self.holm_p),
            "failed independent paired evidence"
        );
        Ok(())
    }
}

pub fn sha256(buf: &[u8]) -> String {
    digest(&SHA256, buf)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn check_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl Review {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.format == 1 && self.release_as_issued,
            "unapproved research artifact"
        );
        for d in [
            &self.bundle_sha256,
            &self.metrics_sha256,
            &self.reference_sha256,
            &self.protocol_sha256,
            &self.receipts_sha256,
            &self.planned_keys_sha256,
            &self.evaluated_keys_sha256,
        ] {
            ensure!(check_digest(d), "invalid release digest");
        }
        ensure!(
            self.bundle_sha256 != self.reference_sha256,
            "candidate is its own reference"
        );
        ensure!(
            self.planned_keys_sha256 == self.evaluated_keys_sha256
                && self.missing == 0
                && self.eligible > 0
                && self.verified_receipts == self.eligible,
            "incomplete as-issued comparison"
        );
        ensure!(
            self.family_size > 0 && self.holdout_start <= self.holdout_end,
            "invalid confirmation window"
        );
        self.mae.validate().context("MAE")?;
        self.crps.validate().context("CRPS")?;
        Ok(())
    }
}

fn regular(dir: &Path, name: &str) -> Result<Vec<u8>> {
    let path = dir.join(name);
    let info = fs::symlink_metadata(&path).with_context(|| format!("missing reviewed artifact {}", path.display()))?;
    ensure!(info.file_type().is_file(), "expected a regular file {}", path.display());
    fs::read(&path).with_context(|| path.display().to_string())
}

impl Release {
    pub fn load(dir: &Path, now: NaiveDate) -> Result<Self> {
        let review: Review = serde_json::from_slice(&regular(dir, "review.json")?).context("reading review.json")?;
        review.validate()?;
        ensure!(review.holdout_end < now, "validation period has not elapsed");
        let weights = regular(dir, "bundle.json.gz")?;
        ensure!(
            sha256(&weights) == review.bundle_sha256,
            "reviewed weights differ from actual bytes"
        );
        let summary = regular(dir, "metrics.json")?;
        ensure!(
            sha256(&summary) == review.metrics_sha256,
            "reviewed scores differ from actual bytes"
        );
        let metrics: Metrics = serde_json::from_slice(&summary)?;
        ensure!(
            metrics.holdout_start == review.holdout_start.to_string()
                && metrics.holdout_end == review.holdout_end.to_string(),
            "inconsistent verification dates"
        );
        metrics.worth_shipping()?;
        ensure!(
            metrics.by_city.len() == STATIONS.len()
                && metrics
                    .by_city
                    .iter()
                    .all(|s| s.is_some_and(|s| s.n > 0 && s.mae.is_finite() && s.mae >= 0.))
                && metrics.coverage.iter().all(|c| (0.0..=1.).contains(c)),
            "missing city or interval validation"
        );
        let bundle = Bundle::decode(&weights[..])?;
        let last: NaiveDate = bundle.trained_through.parse()?;
        ensure!(
            last.checked_add_days(Days::new(7))
                .is_some_and(|d| d < review.holdout_start),
            "holdout overlaps training or the seven-day embargo"
        );
        Ok(Self {
            bundle,
            metrics,
            model_id: review.bundle_sha256,
        })
    }
}

fn ordered(lo: Option<f64>, point: Option<f64>, hi: Option<f64>) -> bool {
    match (lo, point, hi) {
        (Some(a), Some(b), Some(c)) => a.is_finite() && b.is_finite() && c.is_finite() && a <= b && b <= c,
        (None, None, None) => true,
        _ => false,
    }
}

/// Catch inconsistent probabilities, ranges and output grids before writing a publication.
pub fn check_forecast(f: &Forecast) -> Result<()> {
    ensure!(
        f.schema_version == SCHEMA && f.cities.len() == STATIONS.len(),
        "wrong output grid"
    );
    let chance = |x: f64| (0.0..=1.).contains(&x);
    let issue = hour_of(f.generated_at_utc.parse::<DateTime<Utc>>()?);
    let start = to_utc(issue + 1);
    for (city, station) in f.cities.iter().zip(STATIONS) {
        let h = &city.hourly;
        ensure!(
            city.city == station.city
                && city.timezone == station.tz.name()
                && h.first_hour_utc.parse::<DateTime<Utc>>()? == start
                && h.temperature_c.len() == HORIZON
                && h.low_c.len() == HORIZON
                && h.high_c.len() == HORIZON
                && h.models_mean_c.len() == HORIZON
                && h.rain_3h.len() == HORIZON / SLOT
                && city.daily.len() == DAYS as usize,
            "incomplete city alignment"
        );
        ensure!(
            h.rain_3h.iter().flatten().copied().all(chance) && h.models_mean_c.iter().flatten().all(|x| x.is_finite()),
            "invalid weather data"
        );
        ensure!(
            h.temperature_c.iter().any(Option::is_some),
            "no forecasts for {}",
            station.city
        );
        for j in 0..HORIZON {
            ensure!(
                ordered(h.low_c[j], h.temperature_c[j], h.high_c[j]),
                "invalid temperature interval"
            );
        }
        let today = local_date(issue, station.tz);
        for (k, d) in city.daily.iter().enumerate() {
            ensure!(
                today
                    .checked_add_days(Days::new(k as u64))
                    .is_some_and(|date| date.to_string() == d.date),
                "bad local date for {}",
                station.city
            );
            ensure!(
                ordered(d.max_low_c, d.max_c, d.max_high_c)
                    && ordered(d.min_low_c, d.min_c, d.min_high_c)
                    && d.min_c.zip(d.max_c).is_none_or(|(a, b)| a <= b)
                    && d.rain_probability.is_none_or(chance)
                    && d.thunder_probability.is_none_or(chance)
                    && d.rain_mm.is_none_or(|x| x >= 0. && x.is_finite()),
                "invalid daily range or probability"
            );
        }
    }
    Ok(())
}
