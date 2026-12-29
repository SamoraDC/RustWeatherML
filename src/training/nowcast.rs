//! Learns how the errors of the last day come back in the next hours.

use crate::models::{
    linear::{at, backward, factor, forward},
    nowcast::{summaries, Nowcast, REACH, SUMMARIES},
};
use std::array::from_fn;

/// The errors of the day-ahead forecasts of one station, hour by hour, NaN where they are not known.
pub struct Record {
    pub errors: Vec<f32>,
    /// Solar hour of every position.
    pub solar: Vec<usize>,
}

const PAIRS: usize = SUMMARIES * (SUMMARIES + 1) / 2;
/// How many samples the pooled weights are worth when a solar hour gets its own.
const TRUST: f64 = 300.0;
/// Neighbouring solar hours help each other.
const KERNEL: [(usize, f64); 5] = [
    (22, 1.0 / 3.0),
    (23, 2.0 / 3.0),
    (0, 1.0),
    (1, 2.0 / 3.0),
    (2, 1.0 / 3.0),
];

/// Sums for a least-squares problem.
#[derive(Clone, Copy, Default)]
struct Sums {
    xx: [f64; PAIRS],
    xy: [f64; SUMMARIES],
}

impl Sums {
    fn add(&mut self, other: &Sums, weight: f64) {
        self.xx.iter_mut().zip(other.xx).for_each(|(a, b)| *a += weight * b);
        self.xy.iter_mut().zip(other.xy).for_each(|(a, b)| *a += weight * b);
    }

    /// The best weights, held close to `usual` as if `trust` squared errors supported it.
    fn solve(&self, usual: [f64; SUMMARIES], trust: f64) -> [f64; SUMMARIES] {
        let mut root = self.xx;
        (0..SUMMARIES).for_each(|i| root[at(i, i)] += trust);
        let mut w = from_fn(|i| self.xy[i] + trust * usual[i]);
        factor(&mut root, SUMMARIES);
        forward(&root, &mut w);
        backward(&root, &mut w);
        w
    }
}

/// A fit-period diagnostic for callers with immediate reports. The training
/// pipeline below calibrates its remaining variance on prospective residuals.
pub fn fit(records: &[Record]) -> Nowcast {
    fit_with_lags(records, &vec![0; records.len()])
}

fn fit_with_lags(records: &[Record], lag: &[usize]) -> Nowcast {
    assert_eq!(records.len(), lag.len());
    assert!(
        records.iter().all(|r| r.errors.len() == r.solar.len()
            && r.solar.iter().all(|h| *h < 24)
            && r.errors.iter().all(|e| !e.is_infinite())),
        "invalid nowcast diary"
    );
    let mut weights = Vec::with_capacity(REACH);
    let mut left = Vec::with_capacity(REACH);
    for ahead in 1..=REACH {
        // Equality can be used to estimate the present hour when the latest
        // report is exactly this old. It is not a future forecast.
        let feasible = || {
            records
                .iter()
                .zip(lag)
                .filter_map(|(r, &delay)| (delay <= ahead).then_some(r))
        };
        let known = || feasible().flat_map(|r| &r.errors).filter(|e| e.is_finite());
        let trust = TRUST * known().map(|e| f64::from(*e).powi(2)).sum::<f64>() / known().count().max(1) as f64;
        if trust == 0. {
            weights.push([[0.; SUMMARIES]; 24]);
            left.push(1.);
            continue;
        }
        let mut hours = [Sums::default(); 24];
        let cases = || {
            let of = |r: &'_ Record| {
                (0..r.errors.len().saturating_sub(ahead))
                    .map(|j| (j, r.errors[j + ahead]))
                    .collect::<Vec<_>>()
            };
            feasible().flat_map(move |r| of(r).into_iter().map(move |(j, later)| (r, j, later)))
        };
        let cases = || cases().filter(|(r, j, later)| !r.errors[*j].is_nan() && !later.is_nan());
        for (r, j, later) in cases() {
            let x = summaries(&r.errors, j, ahead).map(f64::from);
            let sums = &mut hours[r.solar[j]];
            for a in 0..SUMMARIES {
                (0..=a).for_each(|b| sums.xx[at(a, b)] += x[a] * x[b]);
                sums.xy[a] += x[a] * f64::from(later);
            }
        }
        // First the newest error alone, then all the summaries at any hour, then each solar hour.
        let mut all = Sums::default();
        hours.iter().for_each(|h| all.add(h, 1.0));
        let newest = from_fn(|i| {
            if i == 0 && all.xx[0] > 0.0 {
                all.xy[0] / all.xx[0]
            } else {
                0.0
            }
        });
        let any = all.solve(newest, trust);
        let own: [[f32; SUMMARIES]; 24] = from_fn(|hour| {
            let mut near = Sums::default();
            KERNEL
                .iter()
                .for_each(|(away, weight)| near.add(&hours[(hour + away) % 24], *weight));
            near.solve(any, trust).map(|w| w as f32)
        });
        let (mut before, mut after) = (0.0, 0.0);
        for (r, j, later) in cases() {
            let shift: f32 = summaries(&r.errors, j, ahead)
                .iter()
                .zip(&own[r.solar[j]])
                .map(|(x, w)| x * w)
                .sum();
            before += f64::from(later).powi(2);
            after += f64::from(later - shift).powi(2);
        }
        weights.push(own);
        left.push(if before > 0.0 {
            (after / before).sqrt() as f32
        } else {
            1.0
        });
    }
    Nowcast { weights, left }
}

/// Preserve each prefix forecast of the residual when fitting the factor
/// by which its uncertainty changes. Only the final weights use the full grid.
pub fn fit_forward(records: &[Record], lags: &[usize], first: usize) -> anyhow::Result<Nowcast> {
    use super::{forward::calendar, hourly::BEFORE};
    use anyhow::ensure;
    let count = records.first().map_or(0, |r| r.errors.len());
    ensure!(
        first < count
            && records.iter().all(|r| r.errors.len() == count
                && r.solar.len() == count
                && r.solar.iter().all(|&h| h < 24)
                && r.errors.iter().all(|e| !e.is_infinite())
                && r.errors[..first].iter().all(|e| e.is_nan()))
            && records.len() == lags.len()
            && lags.iter().all(|&h| h <= 24),
        "inconsistent forward histories"
    );
    let schedule = calendar(first as i64..count as i64)?;
    let mut total = [(0., 0.); REACH];
    for part in schedule {
        let stop = part.start.saturating_sub(BEFORE).max(0) as usize;
        let prefix: Vec<_> = records
            .iter()
            .map(|r| Record {
                errors: r.errors[..stop].to_vec(),
                solar: r.solar[..stop].to_vec(),
            })
            .collect();
        let early = fit_with_lags(&prefix, lags);
        for (r, &lag) in records.iter().zip(lags) {
            for i in part.start as usize..part.end as usize {
                if !r.errors[i].is_finite() {
                    continue;
                }
                for ahead in lag.max(1)..=i.min(REACH) {
                    let last = i - ahead;
                    if r.errors[last].is_finite() {
                        let (shift, _) = early.after(&r.errors, last, r.solar[last], ahead);
                        let (before, after) = &mut total[ahead - 1];
                        *before += f64::from(r.errors[i]).powi(2);
                        *after += f64::from(r.errors[i] - shift).powi(2);
                    }
                }
            }
        }
    }
    let mut final_fit = fit_with_lags(records, lags);
    for (v, (before, after)) in final_fit.left.iter_mut().zip(total) {
        *v = if before > 0. && after > 0. {
            (after / before).sqrt() as f32
        } else {
            1.
        };
    }
    Ok(final_fit)
}
