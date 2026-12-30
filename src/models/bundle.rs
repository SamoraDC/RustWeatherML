//! Everything the forecast job needs, in one file.

use super::{gbdt::Forest, nowcast::Nowcast, paths::Paths, workshop::Workshop};
use crate::{
    data::LEADS,
    features::{
        daily::{self, Daily, Extreme, Row},
        hourly::{self, Hourly},
        rain::{self, Outcome, Rain},
        raw,
    },
};
use anyhow::{ensure, Context, Result};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::{fs::File, ops::Range, path::Path};

/// A global teacher plus optional per-city students.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HourlyModel {
    pub teacher: Forest,
    /// By city id; `None` where a student did not improve on the teacher.
    pub students: Vec<Option<Forest>>,
}

impl HourlyModel {
    /// Degrees to add to the multi-model mean.
    pub fn correction(&self, city: usize, row: &[f32]) -> f32 {
        let student = self
            .students
            .get(city)
            .and_then(Option::as_ref)
            .map_or(0.0, |s| s.predict(row));
        self.teacher.predict(row) + student
    }

    /// Corrected temperature for every hour and lead of a city (NaN without any NWP model).
    pub fn forecast(&self, features: &Hourly) -> Vec<[f32; LEADS]> {
        self.forecast_range(features, 0..features.series().len())
    }

    /// Same, but only for the given positions; the others are NaN.
    pub fn forecast_range(&self, features: &Hourly, range: std::ops::Range<usize>) -> Vec<[f32; LEADS]> {
        let mut out = vec![[f32::NAN; LEADS]; features.series().len()];
        for i in range {
            for (lead, cell) in out[i].iter_mut().enumerate() {
                if let Some(row) = features.row(i, lead) {
                    *cell = features.mean(i, lead) + self.correction(features.city(), &row);
                }
            }
        }
        out
    }
}

/// Daily maximum or minimum, from two opinions on what the extreme of the hourly forecast misses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtremeModel {
    /// The first opinion: trees that know the whole day.
    pub forest: Forest,
    /// The second one: the middle of the possible days. This part of its surplus over the extreme of the forecast
    /// counts, by lead.
    pub surplus: [f32; LEADS],
    /// What the second opinion lacks at each station, °C, `[city][lead]`.
    pub offset: Vec<[f32; LEADS]>,
}

impl ExtremeModel {
    /// The extreme of the day according to the trees and to the possible days. `middle` is the extreme that half of
    /// these exceed.
    pub fn opinions(&self, city: usize, lead: usize, row: &Row, middle: f32) -> [f32; 2] {
        let trees = self.forest.predict(&row.x);
        let days = self.surplus[lead] * (middle - row.base) + self.offset[city][lead];
        [trees, days].map(|lacks| row.base + lacks)
    }
}

/// What a station report adds to the chances of the hours right after it, in log-odds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Echo {
    /// If the station was `[dry, wet]`.
    pub rain: [f32; 2],
    /// If it reported `[no thunder, thunder]`.
    pub thunder: [f32; 2],
}

/// Chance of rain and of thunder at the station during any time window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChanceModel {
    pub rain: Forest,
    pub thunder: Forest,
    /// By hours between the report and the window; it is meant for windows of a few hours.
    pub echo: Vec<Echo>,
}

impl ChanceModel {
    /// Chances in a window that starts after the station report at position `last`.
    pub fn after(&self, last: usize, features: &Rain, window: Range<usize>, lead: usize) -> Option<Outcome> {
        let chance = self.of(features, window.clone(), lead)?;
        if !features.report_usable(last, window.start, lead) {
            return Some(chance);
        }
        let Some(echo) = self.echo.get(window.start - last - 1) else {
            return Some(chance);
        };
        let seen = features.truth(last..last + 1);
        let nudge = |p: f32, seen: f32, shift: [f32; 2]| match seen {
            s if s.is_nan() => p,
            s if shift[usize::from(s > 0.5)] == 0. => p,
            s => 1.0 / (1.0 + (1.0 - p) / p * (-shift[usize::from(s > 0.5)]).exp()),
        };
        Some(Outcome {
            rain: nudge(chance.rain, seen.rain, echo.rain),
            thunder: nudge(chance.thunder, seen.thunder, echo.thunder),
        })
    }

    /// Chances according to the weather models.
    pub fn of(&self, features: &Rain, window: Range<usize>, lead: usize) -> Option<Outcome> {
        let first = window.start;
        let whole = self.unconstrained(features, window.clone(), lead, first)?;
        const PART: usize = crate::production::forecast::SLOT;
        if window.len() <= PART {
            return Some(whole);
        }
        let parts: Vec<_> = window
            .clone()
            .step_by(PART)
            .map(|i| {
                let part = i..(i + PART).min(window.end);
                let answer = self
                    .unconstrained(features, part.clone(), lead, first)
                    .unwrap_or(Outcome::UNKNOWN);
                (part, answer)
            })
            .collect();
        Some(whole.agreeing_with(&parts, &window))
    }

    /// Raw tree probability, for calibration diagnostics before logical union constraints.
    pub fn unconstrained(&self, features: &Rain, window: Range<usize>, lead: usize, first: usize) -> Option<Outcome> {
        let row = features.row_at(window, lead, first)?;
        let chance = |forest: &Forest| 1.0 / (1.0 + (-forest.predict(&row)).exp());
        Some(Outcome {
            rain: chance(&self.rain),
            thunder: chance(&self.thunder),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bundle {
    /// Last day of data used for fitting, `YYYY-MM-DD`.
    pub trained_through: String,
    pub hourly_features: Vec<String>,
    pub daily_features: Vec<String>,
    /// The trees for the hourly temperature: one of the opinions that the workshop puts together.
    pub hourly: HourlyModel,
    pub workshop: Workshop,
    pub nowcast: Nowcast,
    pub max: ExtremeModel,
    pub min: ExtremeModel,
    pub rain_features: Vec<String>,
    pub chances: ChanceModel,
}

impl Bundle {
    pub fn extreme(&self, side: Extreme) -> &ExtremeModel {
        match side {
            Extreme::Max => &self.max,
            Extreme::Min => &self.min,
        }
    }

    /// Daily maximum or minimum for a local day, `lead + 1` days ahead: the value and its 80 % range as `[low, value,
    /// high]`.
    pub fn daily(
        &self,
        features: &Daily,
        paths: &[Paths; LEADS],
        day: usize,
        lead: usize,
        side: Extreme,
    ) -> Option<[f32; 3]> {
        let row = features.row(day, lead, side)?;
        let range = paths[lead].extreme(&features.hours(day, lead), side);
        let [trees, days] = self.extreme(side).opinions(features.city(), lead, &row, range[1]);
        let value = (trees + days) / 2.0;
        Some(range.map(|v| v + value - range[1]))
    }

    /// Validate the full model graph before evaluating a row or replacing any artifact.
    /// Matching feature names alone cannot establish structural compatibility.
    pub fn validate(&self) -> Result<()> {
        let n = crate::stations::STATIONS.len();
        let through = self
            .trained_through
            .parse::<chrono::NaiveDate>()
            .context("invalid end of training")?;
        let end = crate::clock::date_start(through) + 24;
        ensure!(
            self.hourly_features == hourly::names()
                && self.daily_features == daily::names()
                && self.rain_features == rain::names(),
            "incompatible feature list"
        );
        ensure!(
            self.hourly.students.len() == n && self.workshop.valid(&raw::names(), end),
            "incompatible stations or model state"
        );
        let check = |m: &Forest, width| m.validate(width).map_err(anyhow::Error::msg);
        check(&self.hourly.teacher, hourly::N)?;
        for student in self.hourly.students.iter().flatten() {
            check(student, hourly::N)?;
        }
        for extreme in [&self.min, &self.max] {
            check(&extreme.forest, daily::N)?;
            ensure!(
                extreme.offset.len() == n
                    && extreme
                        .offset
                        .iter()
                        .flatten()
                        .chain(&extreme.surplus)
                        .all(|v| v.is_finite()),
                "invalid extreme calibration"
            );
        }
        let now = &self.nowcast;
        ensure!(
            now.weights.len() == super::nowcast::REACH
                && now.left.len() == super::nowcast::REACH
                && now.weights.iter().flatten().flatten().all(|x| x.is_finite())
                && now.left.iter().all(|v| v.is_finite() && *v > 0.),
            "invalid short-range model"
        );
        for model in [&self.chances.rain, &self.chances.thunder] {
            check(model, rain::N)?;
        }
        ensure!(
            self.chances
                .echo
                .iter()
                .all(|e| e.thunder.iter().chain(&e.rain).all(|v| v.is_finite())),
            "invalid event odds"
        );
        Ok(())
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let mut file = GzEncoder::new(File::create(path)?, Compression::best());
        serde_json::to_writer(&mut file, self)?;
        file.finish()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::decode(file).with_context(|| format!("reading and validating {}", path.display()))
    }

    /// Decode the exact bytes whose checksum was checked by the release loader.
    pub fn decode(reader: impl std::io::Read) -> Result<Self> {
        let bundle: Self =
            serde_json::from_reader(std::io::BufReader::new(GzDecoder::new(reader))).context("reading bundle")?;
        bundle.validate().context("validating bundle")?;
        Ok(bundle)
    }
}
