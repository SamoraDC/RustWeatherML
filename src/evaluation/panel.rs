//! A fixed evaluation grid for nominal hourly day-ahead predictions.
//!
//! The reference and observations are locked first. A challenger supplies exactly one
//! forecast or explicit abstention for each key, never its own version of the truth.
//! Abstaining gives zero gain against the reference at that key and prevents qualification.
//! These clock keys alone cannot prove that forecasts existed at issue.
use crate::{clock::Hour, data::LEADS};
use anyhow::{ensure, Context, Result};
use serde::Serialize;
const WEEK: usize = 7 * 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub station: usize,
    pub valid: Hour,
    /// 1, 2 or 3 nominal days ahead.
    pub lead: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Target {
    pub key: Key,
    pub observed: Option<f64>,
    pub reference: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct Prediction {
    pub key: Key,
    pub temperature: Option<f64>,
}

#[derive(Debug)]
pub struct Plan {
    targets: Vec<Target>,
    stations: usize,
    weeks: usize,
    first: Hour,
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Counts {
    pub scheduled: usize,
    pub missing_observation: usize,
    pub missing_reference: usize,
    pub missing_challenger: usize,
    pub eligible: usize,
    pub fallback: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct Cell {
    counts: Counts,
    reference: f64,
    absolute: f64,
    square: f64,
    bias: f64,
    within_one: usize,
}

impl Cell {
    fn add(&mut self, t: Target, p: Prediction) {
        let c = &mut self.counts;
        c.scheduled += 1;
        c.missing_observation += usize::from(t.observed.is_none());
        c.missing_reference += usize::from(t.reference.is_none());
        c.missing_challenger += usize::from(p.temperature.is_none());
        let (Some(y), Some(a)) = (t.observed, t.reference) else {
            return;
        };
        c.eligible += 1;
        c.fallback += usize::from(p.temperature.is_none());
        let e = p.temperature.unwrap_or(a) - y;
        self.reference += (a - y).abs();
        self.absolute += e.abs();
        self.square += e * e;
        self.bias += e;
        self.within_one += usize::from(e.abs() <= 1.);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    pub counts: Counts,
    pub by_week: Vec<Counts>,
    pub by_station: Vec<Counts>,
    pub by_lead: [Counts; LEADS],
    pub mae_reference: f64,
    pub mae: f64,
    pub rmse: f64,
    pub bias: f64,
    pub within_one: f64,
    pub relative_percent: Option<f64>,
    pub station_percent: Vec<Option<f64>>,
    /// Additive influence on the percentage gain. Its mean is the overall gain.
    pub week_percent: Vec<Option<f64>>,
}

impl Comparison {
    pub fn require_complete(&self) -> Result<()> {
        ensure!(
            self.counts.eligible > 0 && self.counts.fallback == 0,
            "challenger omitted an eligible forecast"
        );
        ensure!(
            self.by_station
                .iter()
                .chain(&self.by_week)
                .chain(&self.by_lead)
                .all(|x| x.eligible > 0),
            "empty station, week, or horizon"
        );
        Ok(())
    }
}

impl Plan {
    /// Require a full station-major grid, ordered by valid hour then lead.
    /// A missing thermometer is carried on all three keys.
    pub fn new(first: Hour, weeks: usize, stations: usize, targets: Vec<Target>) -> Result<Self> {
        let n = weeks
            .checked_mul(WEEK)
            .and_then(|v| v.checked_mul(stations))
            .and_then(|v| v.checked_mul(LEADS))
            .context("oversized schedule")?;
        ensure!(n > 0 && n == targets.len(), "truncated or empty schedule");
        let hours = weeks * WEEK;
        for (i, t) in targets.iter().enumerate() {
            let h = i / LEADS;
            let valid = first.checked_add(i64::try_from(h % hours)?).context("hour overflow")?;
            ensure!(
                t.key
                    == Key {
                        station: h / hours,
                        valid,
                        lead: i % LEADS + 1
                    },
                "duplicate or misplaced target"
            );
            ensure!(
                t.observed.is_none_or(f64::is_finite) && t.reference.is_none_or(f64::is_finite),
                "invalid thermometer or reference"
            );
            if i % LEADS != 0 {
                ensure!(t.observed == targets[i - 1].observed, "lead-dependent truth");
            }
        }
        Ok(Self {
            targets,
            weeks,
            stations,
            first,
        })
    }

    pub fn compare(&self, challenger: impl IntoIterator<Item = Prediction>) -> Result<Comparison> {
        let mut iter = challenger.into_iter();
        let mut total = Cell::default();
        let mut stations = vec![Cell::default(); self.stations];
        let mut weeks = vec![Cell::default(); self.weeks];
        let mut leads = [Cell::default(); LEADS];
        let mut slots = vec![vec![Cell::default(); self.weeks]; self.stations];
        for &t in &self.targets {
            let p = iter.next().context("truncated challenger grid")?;
            ensure!(
                t.key == p.key && p.temperature.is_none_or(f64::is_finite),
                "miskeyed or invalid forecast"
            );
            let i = t.key.station;
            let w = usize::try_from(t.key.valid - self.first)? / WEEK;
            for cell in [
                &mut total,
                &mut stations[i],
                &mut weeks[w],
                &mut leads[t.key.lead - 1],
                &mut slots[i][w],
            ] {
                cell.add(t, p);
            }
        }
        ensure!(iter.next().is_none(), "extra challenger row");
        ensure!(
            stations.iter().all(|s| s.counts.eligible > 0),
            "empty reference at a station"
        );
        ensure!(
            [total.reference, total.absolute, total.square, total.bias]
                .iter()
                .all(|x| x.is_finite()),
            "loss overflow"
        );
        let count = self.stations as f64;
        let mean =
            |f: fn(&Cell, f64) -> f64| stations.iter().map(|s| f(s, s.counts.eligible as f64)).sum::<f64>() / count;
        let percent = |s: &Cell| {
            if s.reference > 0. {
                Some(100. * (1. - s.absolute / s.reference))
            } else {
                None
            }
        };
        let station_percent: Vec<_> = stations.iter().map(percent).collect();
        let relative_percent = station_percent.iter().copied().sum::<Option<f64>>().map(|v| v / count);
        let week_percent = (0..self.weeks)
            .map(|w| {
                relative_percent.map(|_| {
                    100. * self.weeks as f64 / count
                        * (0..self.stations)
                            .map(|i| {
                                let s = slots[i][w];
                                (s.reference - s.absolute) / stations[i].reference
                            })
                            .sum::<f64>()
                })
            })
            .collect::<Vec<_>>();
        ensure!(
            station_percent
                .iter()
                .chain(&week_percent)
                .chain([&relative_percent])
                .all(|x| x.is_none_or(f64::is_finite)),
            "percentage overflow"
        );
        Ok(Comparison {
            counts: total.counts,
            by_station: stations.iter().map(|v| v.counts).collect(),
            by_week: weeks.iter().map(|v| v.counts).collect(),
            by_lead: leads.map(|v| v.counts),
            mae_reference: mean(|s, n| s.reference / n),
            mae: mean(|s, n| s.absolute / n),
            rmse: mean(|s, n| (s.square / n).sqrt()),
            bias: mean(|s, n| s.bias / n),
            within_one: mean(|s, n| s.within_one as f64 / n),
            relative_percent,
            station_percent,
            week_percent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> (Vec<Target>, Vec<Prediction>) {
        let mut plan = Vec::new();
        let mut predictions = Vec::new();
        for valid in 0..7 * 24 {
            for lead in 1..=3 {
                let key = Key {
                    station: 0,
                    valid,
                    lead,
                };
                plan.push(Target {
                    key,
                    observed: Some(if valid == 12 { 10. } else { 0. }),
                    reference: Some(0.),
                });
                predictions.push(Prediction {
                    key,
                    temperature: Some(0.),
                });
            }
        }
        (plan, predictions)
    }
    #[test]
    fn suppression_cannot_remove_difficult_hours() {
        let (targets, mut preds) = example();
        let plan = Plan::new(0, 1, 1, targets).unwrap();
        let complete = plan.compare(preds.clone()).unwrap();
        complete.require_complete().unwrap();
        for q in &mut preds[36..39] {
            q.temperature = None;
        }
        let report = plan.compare(preds).unwrap();
        assert_eq!(report.counts.eligible, 504);
        assert_eq!(report.counts.fallback, 3);
        assert_eq!(report.mae, complete.mae);
        assert_eq!(report.relative_percent, Some(0.));
        assert!(report.require_complete().is_err());
    }
    #[test]
    fn omitted_keys_duplicates_and_nonfinite_predictions_fail() {
        let (targets, mut preds) = example();
        let plan = Plan::new(0, 1, 1, targets.clone()).unwrap();
        assert!(plan.compare(preds[1..].iter().copied()).is_err());
        preds[0].temperature = Some(f64::NAN);
        assert!(plan.compare(preds.clone()).is_err());
        preds[0] = preds[1];
        assert!(plan.compare(preds).is_err());
        let mut bad = targets.clone();
        bad[0].observed = None;
        assert!(Plan::new(0, 1, 1, bad).is_err());
        assert!(Plan::new(i64::MAX, 1, 1, targets).is_err());
    }
    #[test]
    fn the_reference_and_missing_truth_determine_eligibility() {
        let (mut targets, mut preds) = example();
        for x in &mut targets[..3] {
            x.observed = None;
        }
        targets[5].reference = None;
        for q in &mut preds[36..39] {
            q.temperature = Some(10.);
        }
        preds[5].temperature = None;
        let p = Plan::new(0, 1, 1, targets).unwrap().compare(preds).unwrap();
        p.require_complete().unwrap();
        assert_eq!(
            (p.counts.eligible, p.counts.missing_challenger, p.counts.fallback),
            (500, 1, 0)
        );
        assert_eq!(p.relative_percent, Some(100.));
        assert_eq!(p.week_percent, [Some(100.)]);
    }
}
