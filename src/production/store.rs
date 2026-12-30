//! Files written by every run, and how past runs are read back.

use super::forecast::{Forecast, HORIZON, SCHEMA};
use crate::{
    clock::{hour_of, to_utc},
    data::CitySeries,
    evaluation::verification::{verify, IssueCoverage, Persistence, Run, Scoreboard, Tomorrow},
    stations::STATIONS,
};
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, NaiveDateTime, TimeDelta, Utc};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs, io::Write, path::Path};

/// What is kept of each run: just enough to verify it later.
#[derive(Serialize, Deserialize)]
struct Archived {
    schema_version: u32,
    generated_at_utc: String,
    first_hour_utc: String,
    cities: Vec<ArchivedCity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    as_issued: Option<Persistence>,
}

#[derive(Serialize, Deserialize)]
struct ArchivedCity {
    city: String,
    temperature_c: Vec<Option<f64>>,
    models_mean_c: Vec<Option<f64>>,
    rain_3h: Vec<Option<f64>>,
    tomorrow: Option<Tomorrow>,
}

/// Name of the file of a run, e.g. `2026-12-23T21Z.json` (the same pattern as earlier versions).
fn file_name(time: DateTime<Utc>) -> String {
    time.format("%Y-%m-%dT%HZ.json").to_string()
}

/// Archive a legacy forecast without a contemporaneous comparator.
pub fn save(dir: &Path, forecast: &Forecast, issue: DateTime<Utc>) -> Result<()> {
    save_inner(dir, forecast, issue, None, None)
}

/// A forecast with a baseline computed before its verifying observations arrive.
pub fn save_issued(
    dir: &Path,
    forecast: &Forecast,
    issue: DateTime<Utc>,
    model_id: &str,
    persistence: Persistence,
) -> Result<()> {
    ensure!(
        !model_id.is_empty() && persistence.aligned(hour_of(issue), STATIONS.len()),
        "bad issue reference"
    );
    super::release::check_forecast(forecast)?;
    save_inner(dir, forecast, issue, Some(model_id.to_owned()), Some(persistence))
}

fn save_inner(
    dir: &Path,
    forecast: &Forecast,
    issue: DateTime<Utc>,
    model_id: Option<String>,
    as_issued: Option<Persistence>,
) -> Result<()> {
    ensure!(
        forecast.schema_version == SCHEMA
            && forecast.generated_at_utc.parse::<DateTime<Utc>>()?.timestamp() == issue.timestamp(),
        "timestamp or schema mismatch"
    );
    ensure!(
        forecast.cities.len() == STATIONS.len()
            && forecast.cities.iter().zip(STATIONS).all(|(c, s)| {
                c.city == s.city
                    && c.hourly.first_hour_utc.parse::<DateTime<Utc>>().ok() == Some(to_utc(hour_of(issue) + 1))
                    && c.hourly.temperature_c.len() == HORIZON
                    && c.hourly.models_mean_c.len() == HORIZON
                    && c.hourly.rain_3h.len() == HORIZON / 3
            }),
        "misaligned forecast"
    );
    fs::create_dir_all(dir)?;
    let archived = Archived {
        schema_version: SCHEMA,
        model_id,
        as_issued,
        generated_at_utc: forecast.generated_at_utc.clone(),
        first_hour_utc: forecast
            .cities
            .first()
            .map(|c| c.hourly.first_hour_utc.clone())
            .unwrap_or_default(),
        cities: forecast
            .cities
            .iter()
            .map(|c| ArchivedCity {
                city: c.city.clone(),
                temperature_c: c.hourly.temperature_c.clone(),
                models_mean_c: c.hourly.models_mean_c.clone(),
                rain_3h: c.hourly.rain_3h.clone(),
                tomorrow: c.daily.get(1).map(|d| Tomorrow {
                    date: d.date.clone(),
                    max_c: d.max_c,
                    min_c: d.min_c,
                    rain: d.rain_probability,
                }),
            })
            .collect(),
    };
    // A second launch may never change the forecast scored for a prior issue.
    let saved = serde_json::to_string(&archived)? + "\n";
    let latest = serde_json::to_string(forecast)? + "\n";
    let path = dir.join(file_name(issue));
    if path.try_exists()? {
        ensure!(
            fs::read(&path)? == saved.as_bytes(),
            "a different run was already recorded for this hour"
        );
    } else {
        let mut handle = fs::File::create_new(&path)?;
        handle.write_all(saved.as_bytes())?;
        handle.sync_all()?;
    }
    let draft = dir.join(format!(".latest.{}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&draft)?;
    file.write_all(latest.as_bytes())?;
    file.sync_all()?;
    drop(file);
    fs::rename(draft, dir.join("latest.json"))?;
    Ok(())
}

/// Runs published in the `days` before `now`. Files from earlier versions are skipped.
pub fn recent(dir: &Path, now: DateTime<Utc>, days: i64) -> Result<Vec<Run>> {
    recent_filtered(dir, now, days, None, false)
}

/// A live quality report must not silently compare a different model generation.
pub fn recent_issued(dir: &Path, now: DateTime<Utc>, days: i64, model_id: &str) -> Result<Vec<Run>> {
    ensure!(!model_id.is_empty(), "missing model id");
    recent_filtered(dir, now, days, Some(model_id), false)
}

/// A UTC hour is a slot, not proof of when a provider released its data.
/// Construct the whole plan *before* looking for any archives. An off-cycle
/// run never fills in for an absent slot or contributes to its scores.
pub fn verify_scheduled(
    dir: &Path,
    now: DateTime<Utc>,
    days: i64,
    model_id: &str,
    truth: &[CitySeries],
) -> Result<Scoreboard> {
    ensure!(!model_id.is_empty(), "missing model id");
    ensure!(truth.len() == STATIONS.len(), "incomplete station grid");
    ensure!((1..=36500).contains(&days), "invalid schedule duration");
    let end = to_utc(hour_of(now));
    let start = end
        .checked_sub_signed(TimeDelta::days(days))
        .context("invalid UTC window")?;
    let mut due: BTreeSet<_> = (hour_of(start)..hour_of(end))
        .filter(|h| h.rem_euclid(3) == 0)
        .collect();
    let expected = due.len();
    let mut off_cycle = 0;
    let mut scheduled = Vec::new();
    let mut last = None;
    for run in recent_filtered(dir, end, days, Some(model_id), true)? {
        let issued = run.first_hour - 1;
        ensure!(last != Some(issued), "duplicate issue hour");
        last = Some(issued);
        if issued.rem_euclid(3) == 0 {
            ensure!(due.remove(&issued), "unexpected scheduled hour");
            scheduled.push(run);
        } else {
            off_cycle += 1;
        }
    }
    let mut board = verify(&scheduled, truth);
    ensure!(
        board.runs == scheduled.len()
            && board.runs == board.with_recorded_reference
            && board.runs + due.len() == expected,
        "a scheduled issue disappeared during verification"
    );
    board.issues = Some(IssueCoverage {
        start_utc: start.to_rfc3339(),
        end_exclusive_utc: end.to_rfc3339(),
        expected,
        off_cycle,
        missing_utc: due.into_iter().map(|h| to_utc(h).to_rfc3339()).collect(),
    });
    Ok(board)
}

fn recent_filtered(
    dir: &Path,
    now: DateTime<Utc>,
    days: i64,
    model_id: Option<&str>,
    whole_hours: bool,
) -> Result<Vec<Run>> {
    ensure!((0..=36500).contains(&days), "invalid monitoring interval");
    let mut runs = Vec::new();
    if !dir.try_exists()? {
        return Ok(runs);
    }
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let Some(stamp) = name.strip_suffix("Z.json") else {
            continue;
        };
        let Ok(time) = NaiveDateTime::parse_from_str(&format!("{stamp}:00"), "%Y-%m-%dT%H:%M") else {
            continue;
        };
        // The scheduled caller supplies an exact UTC lower/upper boundary.
        // Ignore the open hour and the preceding window before reading a file.
        if whole_hours && (time.and_utc() >= now || now - time.and_utc() > TimeDelta::days(days)) {
            continue;
        }
        if time.and_utc() > now || now - time.and_utc() > TimeDelta::days(days) + TimeDelta::hours(1) {
            continue;
        }
        let raw = fs::read(&path)?;
        // The current series can exclude only an identified different
        // generation or a known legacy format. An unreadable file must
        // never be silently dropped from a strict quality comparison.
        if let Some(wanted) = model_id {
            #[derive(Deserialize)]
            struct Header {
                model_id: Option<String>,
                as_issued: Option<serde::de::IgnoredAny>,
            }
            let h: Header =
                serde_json::from_slice(&raw).with_context(|| format!("unreadable archive {}", path.display()))?;
            ensure!(
                h.model_id.is_some() || h.as_issued.is_none(),
                "missing model identifier in {}",
                path.display()
            );
            if h.model_id.as_deref() != Some(wanted) {
                continue;
            }
            ensure!(
                name == file_name(time.and_utc()),
                "ambiguous archive name {}",
                path.display()
            );
        }
        let Ok(run) = serde_json::from_slice::<Archived>(&raw) else {
            ensure!(model_id.is_none(), "invalid model archive {}", path.display());
            continue;
        };
        let Ok(first) = run.first_hour_utc.parse::<DateTime<Utc>>() else {
            ensure!(model_id.is_none(), "invalid first hour {}", path.display());
            continue;
        };
        let Ok(issued) = run.generated_at_utc.parse::<DateTime<Utc>>() else {
            ensure!(model_id.is_none(), "invalid issuance {}", path.display());
            continue;
        };
        let age = now - issued;
        if run.schema_version != SCHEMA
            || run.cities.len() != STATIONS.len()
            || hour_of(issued) != hour_of(time.and_utc())
            || first != to_utc(hour_of(issued) + 1)
            || !run.cities.iter().zip(STATIONS).all(|(c, s)| {
                c.city == s.city
                    && c.temperature_c.len() == HORIZON
                    && c.models_mean_c.len() == HORIZON
                    && c.rain_3h.len() == HORIZON / 3
            })
        {
            ensure!(model_id.is_none(), "misaligned model archive {}", path.display());
            continue;
        }
        if age < TimeDelta::zero() || age > TimeDelta::days(days) {
            continue;
        }
        if let Some(wanted) = model_id {
            ensure!(
                run.model_id.as_deref() == Some(wanted) && run.as_issued.is_some(),
                "missing as-issued reference in {}",
                path.display()
            );
        }
        if run
            .as_issued
            .as_ref()
            .is_some_and(|v| !v.aligned(hour_of(issued), STATIONS.len()))
        {
            ensure!(
                model_id.is_none(),
                "misaligned as-issued reference in {}",
                path.display()
            );
            continue;
        }
        let mut verifiable = Run {
            first_hour: hour_of(first),
            as_issued: run.as_issued,
            temperature: Vec::new(),
            models_mean: Vec::new(),
            tomorrow: Vec::new(),
        };
        for city in run.cities {
            verifiable.temperature.push(city.temperature_c);
            verifiable.models_mean.push(city.models_mean_c);
            verifiable.tomorrow.push(city.tomorrow);
        }
        runs.push(verifiable);
    }
    runs.sort_unstable_by_key(|r| r.first_hour);
    Ok(runs)
}
