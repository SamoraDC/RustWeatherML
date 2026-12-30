//! Hold-out results stored next to the models and quoted by the README.

use super::alerts::AlertKind;
use crate::{
    data::LEADS,
    evaluation::{Chance, Score},
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

/// Names of the forecasts that the README and the quality gate compare.
pub const OURS: &str = "This project";
pub const PLAIN: &str = "Mean of the 7 models";
pub const VOTE: &str = "Share of the 7 models with rain";

/// Quality of one source of forecasts at each lead time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Row<T> {
    pub name: String,
    /// `[all cities, Brazil][lead]`.
    pub scores: [[Option<T>; LEADS]; 2],
}

/// Errors in °C.
pub type Comparison = Row<Score>;
/// Quality of chances.
pub type Chances = Row<Chance>;

/// Scores of the source called `name`; all missing if it is not in the list.
pub fn scores<T: Copy>(list: &[Row<T>], name: &str) -> [[Option<T>; LEADS]; 2] {
    list.iter()
        .find(|row| row.name == name)
        .map_or([[None; LEADS]; 2], |row| row.scores)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics {
    pub holdout_start: String,
    pub holdout_end: String,
    pub hourly: Vec<Comparison>,
    pub max: Vec<Comparison>,
    pub min: Vec<Comparison>,
    /// Day-ahead hourly score of each city, in station order.
    pub by_city: Vec<Option<Score>>,
    /// Share of truths inside the 80 % ranges: hourly, maximum, minimum.
    pub coverage: [f64; 3],
    pub rain: RainMetrics,
    pub warnings: Vec<WarningScore>,
}

impl Metrics {
    /// Fails unless the models clearly beat the plain use of the weather models at every lead
    /// time, in all cities and in Brazil. If they do not, the old ones should stay.
    pub fn worth_shipping(&self) -> Result<()> {
        // A summary with matching counts alone cannot establish matching keys.
        // Release also requires the independently verified comparison.
        for key in [OURS, PLAIN] {
            ensure!(
                self.hourly.iter().filter(|v| v.name == key).count() == 1,
                "temperature: missing or ambiguous comparison"
            );
        }
        for key in [OURS, VOTE] {
            ensure!(
                self.rain.day.iter().filter(|v| v.name == key).count() == 1,
                "rain: missing or ambiguous comparison"
            );
        }
        let (ours, plain) = (scores(&self.hourly, OURS), scores(&self.hourly, PLAIN));
        let (rain, vote) = (scores(&self.rain.day, OURS), scores(&self.rain.day, VOTE));
        for (region, lead) in (0..2).flat_map(|r| (0..LEADS).map(move |l| (r, l))) {
            let temperature = ours[region][lead].zip(plain[region][lead]);
            let (a, b) = temperature.context("temperature: no hold-out scores to compare")?;
            ensure!(
                a.n > 0
                    && a.n == b.n
                    && [a, b].iter().all(|q| q.bias.is_finite()
                        && q.rmse.is_finite()
                        && q.mae >= 0.
                        && q.rmse >= q.mae
                        && (0.0..=1.).contains(&q.within_2c))
                    && a.rmse < 0.9 * b.rmse,
                "temperature: hold-out RMSE {:.2} is not 10 % better than {:.2}",
                a.rmse,
                b.rmse
            );
            let chance = rain[region][lead].zip(vote[region][lead]);
            let (a, b) = chance.context("rain: no hold-out scores to compare")?;
            ensure!(
                a.n > 0
                    && a.n == b.n
                    && a.frequency == b.frequency
                    && [a, b]
                        .iter()
                        .all(|q| [q.frequency, q.right, q.brier].iter().all(|v| (0.0..=1.).contains(v)))
                    && a.brier < b.brier,
                "rain: hold-out Brier score {:.3} is not better than {:.3}",
                a.brier,
                b.brier
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RainMetrics {
    /// Any rain during a whole local day.
    pub day: Vec<Chances>,
    pub three_hours: Vec<Chances>,
    pub thunder_day: Vec<Chances>,
    /// Day-ahead chances in ten bins, 0–10 % first: number of days and how often it rained.
    pub reliability: [Option<(usize, f64)>; 10],
}

/// How one kind of warning did.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarningScore {
    pub kind: AlertKind,
    /// `[all cities, Brazil][for tomorrow, for the day after]`.
    pub scores: [[Warned; 2]; 2],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Warned {
    /// Times it really happened, and how many of them had been announced.
    pub events: usize,
    pub caught: usize,
    /// Warnings issued, and how many of them came true.
    pub issued: usize,
    pub right: usize,
}
