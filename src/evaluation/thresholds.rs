//! Cost of decisions at *every* temperature threshold on a locked calendar.
//! Forecasts are 2.5%, 10%, 50%, 90% and 97.5% quantiles in that order.
//! All three leads refer to the same verifying observation. Key order and
//! eligibility are set before the candidate is supplied. This is a diagnostic
//! conditional on fixed forecasts, not a policy for selecting thresholds.
use crate::{clock::Hour, data::LEADS};
use anyhow::{ensure, Context, Result};
use serde::Serialize;

/// Probability numerators. The denominator is forty throughout.
pub const LEVELS: [i64; 5] = [1, 4, 20, 36, 39];
pub type Values = [[f64; LEVELS.len()]; LEADS];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub station: usize,
    pub valid: Hour,
}

#[derive(Debug, Clone)]
pub struct Target {
    pub key: Key,
    pub measured: Option<f64>,
    pub reference: Values,
}

#[derive(Debug, Clone)]
pub struct Predictions {
    pub key: Key,
    pub quantiles: Values,
}

#[derive(Debug)]
pub struct Plan {
    hours: usize,
    targets: Vec<Target>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Segment {
    pub start_inclusive: f64,
    pub end_exclusive: f64,
    /// Sums of forty times the elementary loss, before averaging.
    pub reference_units: i64,
    pub candidate_units: i64,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Area {
    pub reference: f64,
    pub candidate: f64,
    pub favorable: f64,
    pub adverse: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub enum Critical {
    Unresolved,
    NoInitialAdvantage,
    Never,
    Ratio(f64),
}

const TOL: f64 = 1e-10;

impl Area {
    /// Worst signed gain when each threshold may have importance in [1,K].
    /// Weights are constant across verifying times for the same decision.
    pub fn worst(self, k: f64) -> Result<f64> {
        ensure!(k.is_finite() && k >= 1., "invalid weight ratio");
        let gain = (-k).mul_add(self.adverse, self.favorable);
        ensure!(gain.is_finite(), "invalid weighted area");
        Ok(gain)
    }

    pub fn critical(self) -> Critical {
        let gain = self.favorable - self.adverse;
        if !gain.is_finite() || gain.abs() < TOL {
            Critical::Unresolved
        } else if gain <= 0. {
            Critical::NoInitialAdvantage
        } else if self.adverse == 0. {
            Critical::Never
        } else if self.adverse < TOL || !(self.favorable / self.adverse).is_finite() {
            Critical::Unresolved
        } else {
            Critical::Ratio(self.favorable / self.adverse)
        }
    }

    fn check(self) -> Result<()> {
        ensure!(
            [self.reference, self.candidate, self.favorable, self.adverse]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.),
            "invalid area"
        );
        ensure!(
            (self.reference - self.candidate - self.worst(1.)?).abs() <= TOL,
            "threshold integral mismatch"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Cell {
    pub station: usize,
    pub lead: usize,
    pub numerator: i64,
    pub n: usize,
    pub area: Area,
    /// First worst elementary interval on which the reference strictly wins.
    pub counterexample: Option<Segment>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Risk {
    pub area: Area,
    pub worst: [f64; 4],
    pub critical: Critical,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub cells: Vec<Cell>,
    /// Number of station-hours before replication across horizons.
    pub scheduled: usize,
    pub observed: usize,
    pub median: Risk,
    pub wis: Risk,
}

fn validate(v: &Values) -> Result<()> {
    ensure!(
        v.iter()
            .all(|q| q.iter().all(|x| x.is_finite()) && q.windows(2).all(|p| p[0] <= p[1])),
        "nonfinite or crossed quantile"
    );
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Sum(f64, f64);
impl Sum {
    fn add(&mut self, value: f64) {
        let extra = value - self.1;
        let new = self.0 + extra;
        self.1 = (new - self.0) - extra;
        self.0 = new;
    }
}

#[derive(Debug, Clone, Copy)]
struct Change {
    at: f64,
    left: i64,
    right: i64,
}

/// Half-open interval [min(q,y),max(q,y)). Process changes at a single
/// boundary together; no zero-width interval can become a counterexample.
fn charge(events: &mut Vec<Change>, q: f64, y: f64, a: i64, candidate: bool) {
    if q == y {
        return;
    }
    let (lo, hi, units) = if q < y { (q, y, a) } else { (y, q, 40 - a) };
    let (left, right) = if candidate { (0, units) } else { (units, 0) };
    events.push(Change { at: lo, left, right });
    events.push(Change {
        at: hi,
        left: -left,
        right: -right,
    });
}

fn sweep(events: &mut [Change], n: usize) -> Result<(Area, Option<Segment>)> {
    ensure!(n > 0 && n <= i64::MAX as usize / 40, "invalid count");
    events.sort_unstable_by(|a, b| a.at.total_cmp(&b.at));
    let mut total = [Sum::default(); 4];
    let (mut i, mut reference, mut candidate) = (0, 0_i64, 0_i64);
    let (mut debit, mut counterexample) = (0, None);
    while i < events.len() {
        let start = events[i].at;
        while i < events.len() && events[i].at == start {
            reference += events[i].left;
            candidate += events[i].right;
            i += 1;
        }
        ensure!(reference >= 0 && candidate >= 0, "invalid threshold balance");
        if i == events.len() {
            break;
        }
        let end = events[i].at;
        let width = (end - start) / (n as f64 * 40.);
        ensure!(width.is_finite() && width > 0., "unsupported threshold spacing");
        let net = reference - candidate;
        for (acc, v) in total.iter_mut().zip([reference, candidate, net.max(0), (-net).max(0)]) {
            acc.add(width * v as f64);
        }
        if net < debit {
            debit = net;
            counterexample = Some(Segment {
                start_inclusive: start,
                end_exclusive: end,
                reference_units: reference,
                candidate_units: candidate,
            });
        }
    }
    ensure!((reference, candidate) == (0, 0), "unclosed threshold intervals");
    let [reference, candidate, favorable, adverse] = total.map(|s| s.0);
    let area = Area {
        reference,
        candidate,
        favorable,
        adverse,
    };
    area.check()?;
    Ok((area, counterexample))
}

fn summary(cells: &[Cell], median: bool) -> Result<Risk> {
    let mut sums = [Sum::default(); 4];
    let mut count = 0;
    for c in cells.iter().filter(|c| !median || c.numerator == 20) {
        let a = c.area;
        for (s, v) in sums.iter_mut().zip([a.reference, a.candidate, a.favorable, a.adverse]) {
            s.add(v);
        }
        count += 1;
    }
    ensure!(count > 0, "empty groups");
    // MAE = 2 times the median pinball loss. WIS = 2 times the mean
    // pinball loss over the five registered quantile levels.
    let [reference, candidate, favorable, adverse] = sums.map(|s| 2. * s.0 / count as f64);
    let area = Area {
        reference,
        candidate,
        favorable,
        adverse,
    };
    area.check()?;
    Ok(Risk {
        area,
        worst: [area.worst(1.)?, area.worst(1.25)?, area.worst(2.)?, area.worst(5.)?],
        critical: area.critical(),
    })
}

impl Plan {
    /// One row per station and UTC hour, ordered by station then hour.
    pub fn new(first: Hour, stations: usize, hours: usize, targets: Vec<Target>) -> Result<Self> {
        ensure!(
            stations > 0 && hours > 0 && stations.checked_mul(hours) == Some(targets.len()),
            "calendar length mismatch"
        );
        first
            .checked_add(Hour::try_from(hours - 1)?)
            .context("end of calendar overflows")?;
        for (c, city) in targets.chunks_exact(hours).enumerate() {
            ensure!(city.iter().any(|r| r.measured.is_some()), "no target at station {c}");
            for (h, row) in city.iter().enumerate() {
                ensure!(
                    row.key
                        == Key {
                            station: c,
                            valid: first + h as Hour
                        },
                    "invalid target key"
                );
                ensure!(
                    row.measured.is_none_or(|y| y.is_finite()),
                    "invalid verifying observation"
                );
                validate(&row.reference)?;
            }
        }
        Ok(Self { hours, targets })
    }

    /// A prediction stream has no thermometer, eligibility mask or weights.
    /// Any skipped or duplicated key fails the entire evaluation.
    pub fn compare(&self, predictions: impl IntoIterator<Item = Predictions>) -> Result<Report> {
        let mut stream = predictions.into_iter();
        let mut observed = 0;
        let mut cells = Vec::new();
        for (station, rows) in self.targets.chunks_exact(self.hours).enumerate() {
            let mut answers = Vec::new();
            for r in rows {
                let p = stream.next().context("missing candidate key")?;
                ensure!(r.key == p.key, "invalid candidate key");
                validate(&p.quantiles)?;
                if let Some(y) = r.measured {
                    answers.push((y, &r.reference, p.quantiles));
                }
            }
            observed += answers.len();
            let mut events = Vec::new();
            for lead in 0..LEADS {
                for (q, &a) in LEVELS.iter().enumerate() {
                    events.clear();
                    for &(y, left, right) in &answers {
                        charge(&mut events, left[lead][q], y, a, false);
                        charge(&mut events, right[lead][q], y, a, true);
                    }
                    let (area, counterexample) = sweep(&mut events, answers.len())?;
                    cells.push(Cell {
                        station,
                        lead: lead + 1,
                        numerator: a,
                        n: answers.len(),
                        area,
                        counterexample,
                    });
                }
            }
        }
        ensure!(stream.next().is_none(), "extra candidate key");
        Ok(Report {
            median: summary(&cells, true)?,
            wis: summary(&cells, false)?,
            cells,
            scheduled: self.targets.len(),
            observed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paired(cases: &[(f64, f64, Option<f64>)]) -> (Vec<Target>, Vec<Predictions>) {
        cases
            .iter()
            .enumerate()
            .map(|(i, &(a, b, y))| {
                let key = Key {
                    station: 0,
                    valid: i as Hour,
                };
                (
                    Target {
                        key,
                        measured: y,
                        reference: [[a; 5]; LEADS],
                    },
                    Predictions {
                        key,
                        quantiles: [[b; 5]; LEADS],
                    },
                )
            })
            .unzip()
    }

    #[test]
    fn lower_average_error_can_be_reversed_by_temperature_preferences() {
        let (targets, candidate) = paired(&[(3., 0., Some(0.)), (5., 7., Some(5.)), (0., 19., None)]);
        let p = Plan::new(0, 1, 3, targets).unwrap();
        let r = p.compare(candidate).unwrap();
        assert_eq!((r.observed, r.scheduled, r.cells.len()), (2, 3, 15));
        for risk in [r.median, r.wis] {
            assert_eq!(risk.area.reference, 1.5);
            assert_eq!(risk.area.candidate, 1.);
            assert_eq!(risk.worst, [0.5, 0.25, -0.5, -3.5]);
            assert!(matches!(risk.critical,Critical::Ratio(x) if x==1.5));
        }
        let loss = r.cells[2].counterexample.unwrap();
        assert_eq!((loss.start_inclusive, loss.end_exclusive), (5., 7.));
        assert_eq!((loss.reference_units, loss.candidate_units), (0, 20));
    }

    #[test]
    fn ties_mirror_symmetry_and_lack_of_adverse_segments() {
        for sign in [-1., 1.] {
            let (a, b) = paired(&[(2. * sign, sign, Some(0.)), (-0., 0., Some(0.))]);
            let result = Plan::new(0, 1, 2, a.clone()).unwrap().compare(b).unwrap();
            assert!(result.cells.iter().all(|c| c.counterexample.is_none()));
            assert!(matches!(result.median.critical, Critical::Never));
            assert_eq!(result.wis.worst, [0.5; 4]);
            let same = a
                .iter()
                .map(|r| Predictions {
                    key: r.key,
                    quantiles: r.reference,
                })
                .collect::<Vec<_>>();
            let result = Plan::new(0, 1, 2, a).unwrap().compare(same).unwrap();
            assert!(matches!(result.median.critical, Critical::Unresolved));
            assert!(result
                .cells
                .iter()
                .all(|c| c.counterexample.is_none() && c.area.adverse == 0.));
        }
    }

    #[test]
    fn cannot_alter_calendar_or_supply_predictions_only_when_measured() {
        let (a, b) = paired(&[(0., 0., Some(0.)), (1., 3., None)]);
        let p = Plan::new(0, 1, 2, a.clone()).unwrap();
        assert!(p.compare(b[..1].to_vec()).is_err());
        assert!(p.compare(b.iter().rev().cloned()).is_err());
        assert!(p.compare(b.iter().chain(&b).cloned()).is_err());
        let mut x = b.clone();
        x[1].quantiles[2][0] = 4.;
        assert!(p.compare(x.clone()).is_err());
        x[1].quantiles[2][0] = f64::NAN;
        assert!(p.compare(x).is_err());
        let mut invalid = a.clone();
        invalid[0].measured = None;
        assert!(Plan::new(0, 1, 2, invalid).is_err());
        assert!(Plan::new(i64::MAX, 1, 2, a.clone()).is_err());
        let mut invalid = a.clone();
        invalid[1].reference[1][0] = f64::NEG_INFINITY;
        assert!(Plan::new(0, 1, 2, invalid).is_err());
        let mut invalid = a;
        invalid[1] = invalid[0].clone();
        assert!(Plan::new(0, 1, 2, invalid).is_err());
    }

    #[test]
    fn integer_boundary_charges_match_direct_classification() {
        for a in LEVELS {
            for x in -3..=3 {
                for z in -3..=3 {
                    for y in -3..=3 {
                        let mut events = Vec::new();
                        charge(&mut events, x as f64, y as f64, a, false);
                        charge(&mut events, z as f64, y as f64, a, true);
                        let (area, segment) = sweep(&mut events, 1).unwrap();
                        let mut total = [0_i64; 4];
                        for t in -4..=4 {
                            let cost = |q| match (q > t, y > t) {
                                (true, false) => 40 - a,
                                (false, true) => a,
                                _ => 0,
                            };
                            let (l, r) = (cost(x), cost(z));
                            for (s, u) in total.iter_mut().zip([l, r, (l - r).max(0), (r - l).max(0)]) {
                                *s += u;
                            }
                        }
                        assert_eq!(segment.is_some(), total[3] > 0);
                        for (s, v) in
                            total
                                .into_iter()
                                .zip([area.reference, area.candidate, area.favorable, area.adverse])
                        {
                            assert!((s as f64 / 40. - v).abs() < 1e-13);
                        }
                    }
                }
            }
        }
    }
}
