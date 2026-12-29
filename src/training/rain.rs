//! Fits the chance of rain and of thunderstorms.

use crate::{
    clock::Hour,
    data::{observations::Obs, CitySeries, LEADS},
    features::{
        daily::local_days,
        hourly::Hourly,
        rain::{Outcome, Rain, N},
    },
    models::{
        bundle::{ChanceModel, Echo},
        gbdt::{fit, Columns, Loss, Params},
    },
    production::forecast::SLOT,
    stations::STATIONS,
};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::ops::Range;

const CHANCE: Params = Params {
    trees: 200,
    learning_rate: 0.05,
    leaves: 31,
    min_leaf: 50.0,
    l2: 10.0,
    rows: 0.7,
    columns: 0.6,
};

/// The questions people ask: every three hours, and each day from any moment to its end.
fn windows(series: &CitySeries, city: usize) -> Vec<Range<usize>> {
    let short = (0..series.len() / SLOT).map(|k| k * SLOT..(k + 1) * SLOT);
    let days = local_days(series, STATIONS[city].tz);
    let rest = days
        .into_iter()
        .filter(|d| d.complete(series, STATIONS[city].tz))
        .flat_map(|d| d.hours.clone().step_by(SLOT).map(move |start| start..d.hours.end));
    short.chain(rest).collect()
}

/// Hours after a station report during which it still changes the chances.
const ECHO: usize = 6;

/// Fits everything with windows that ended before `until`.
pub fn fit_chances(cities: &[CitySeries], until: Hour) -> Result<ChanceModel> {
    ensure!(
        !cities.is_empty() && cities.len() <= STATIONS.len(),
        "invalid number of rain stations"
    );
    let start = cities[0].start;
    let end = until.min(
        start
            .checked_add(cities[0].len() as Hour)
            .ok_or_else(|| anyhow::anyhow!("invalid station clock"))?,
    );
    ensure!(
        end > start
            && cities.iter().all(|s| s.start == start
                && s.len() == cities[0].len()
                && s.len() == s.precip.len()
                && s.len() == s.phys.len()
                && s.len() == s.temp.len()),
        "incomplete rain prefix"
    );
    // Truncate before constructing windows, adjacent features and cumulative
    // sums. A deadline on labels alone cannot protect a feature near the edge.
    let truncated;
    let cities = if cities[0].hour(cities[0].len()) > end {
        truncated = cities.iter().map(|c| c.before(end)).collect::<Vec<_>>();
        &truncated[..]
    } else {
        cities
    };
    ensure!(
        cities.iter().all(|s| s.obs.iter().all(|o| [o.rain, o.thunder]
            .into_iter()
            .all(|v| v.is_nan() || v == 0. || v == 1.))),
        "invalid rain or thunder indicator"
    );
    let unseen = end - (end - start) / 4..end;
    let stop = unseen
        .start
        .checked_sub(super::hourly::BEFORE)
        .ok_or_else(|| anyhow::anyhow!("invalid rain embargo"))?;
    ensure!(stop > start && !unseen.is_empty(), "no eligible rain prefix");
    let early: Vec<_> = cities.iter().map(|s| s.before(stop)).collect();
    let echo = fit_echo(cities, &fit_trees(&early)?, &unseen);
    drop(early);
    Ok(ChanceModel {
        echo,
        ..fit_trees(cities)?
    })
}

/// Shift in log-odds that makes the forecasts match what happened, given `(forecast, outcome)`.
fn shift(cases: &[(f64, f64)]) -> f64 {
    // The penalized derivative is strictly decreasing, with its unique
    // zero bracketed by ±n. Undamped Newton can oscillate on rare events.
    // All inputs have finite log odds and binary outcomes.
    let n = cases.len() as f64;
    if cases.is_empty() {
        return 0.;
    }
    let (mut low, mut high) = (-n, n);
    for _ in 0..64 {
        let middle = low + (high - low) * 0.5;
        let mut slope = -middle;
        for &(odds, outcome) in cases {
            let p = 1. / (1. + (-odds - middle).exp());
            slope += outcome - p;
        }
        if slope == 0. || middle == low || middle == high {
            return middle;
        }
        if slope > 0. {
            low = middle;
        } else {
            high = middle;
        }
    }
    low + (high - low) * 0.5
}

fn fit_echo(cities: &[CitySeries], trees: &ChanceModel, period: &Range<Hour>) -> Vec<Echo> {
    // City, start of a short window, its forecast and what happened.
    let windows: Vec<(usize, usize, Outcome, Outcome)> = cities
        .par_iter()
        .enumerate()
        .flat_map_iter(|(city, series)| {
            let hourly = Hourly::new(city, &STATIONS[city], series);
            let rain = Rain::new(&hourly);
            (0..series.len() / SLOT)
                .map(|k| k * SLOT..(k + 1) * SLOT)
                .filter(|w| period.contains(&series.hour(w.start)) && series.hour(w.end) <= period.end)
                .filter_map(|w| Some((city, w.start, trees.of(&rain, w.clone(), 0)?, rain.truth(w))))
                .collect::<Vec<_>>()
        })
        .collect();
    let of = |gap: usize, seen: fn(&Obs) -> f32, target: fn(&Outcome) -> f32| {
        [0.0, 1.0].map(|state| {
            let cases: Vec<(f64, f64)> = windows
                .iter()
                .filter(|(city, start, ..)| {
                    // At the hour preceding this slot the nominal archive
                    // cannot contain a later station receipt. No imputation
                    // from a faster source for a slow site.
                    if gap < STATIONS[*city].report_lag().max(cities[*city].report_delay()) {
                        return false;
                    }
                    let last = start.checked_sub(gap + 1);
                    last.is_some_and(|i| seen(&cities[*city].obs[i]) == state)
                })
                .map(|(.., forecast, truth)| (f64::from(target(forecast)), f64::from(target(truth))))
                .filter(|(_, truth)| !truth.is_nan())
                .map(|(p, truth)| (p.clamp(1e-4, 1.0 - 1e-4), truth))
                .map(|(p, truth)| ((p / (1.0 - p)).ln(), truth))
                .collect();
            shift(&cases) as f32
        })
    };
    (0..ECHO)
        .map(|gap| Echo {
            rain: of(gap, |o| o.rain, |c| c.rain),
            thunder: of(gap, |o| o.thunder, |c| c.thunder),
        })
        .collect()
}

fn fit_trees(cities: &[CitySeries]) -> Result<ChanceModel> {
    let rows: Vec<([f32; N], Outcome)> = cities
        .par_iter()
        .enumerate()
        .flat_map_iter(|(city, series)| {
            let hourly = Hourly::new(city, &STATIONS[city], series);
            let rain = Rain::new(&hourly);
            let labelled = windows(series, city)
                .into_iter()
                .map(|w| (rain.truth(w.clone()), w))
                .filter(|(t, _)| t.rain.is_finite() || t.thunder.is_finite());
            labelled
                .flat_map(|(truth, w)| (0..LEADS).map(move |lead| (w.clone(), lead, truth)))
                .filter_map(|(w, lead, truth)| Some((rain.row(w, lead)?, truth)))
                .collect::<Vec<_>>()
        })
        .collect();
    ensure!(
        rows.iter().any(|(_, t)| t.rain.is_finite()),
        "no observed rain windows with forecasts"
    );
    ensure!(
        rows.iter().any(|(_, t)| t.thunder.is_finite()),
        "no observed thunder windows with forecasts"
    );
    let forest = |target: fn(&Outcome) -> f32| {
        let mut x = Columns::with_capacity(rows.len(), N);
        let mut y = Vec::with_capacity(rows.len());
        for (row, truth) in rows.iter().filter(|(_, t)| !target(t).is_nan()) {
            x.push(row);
            y.push(f64::from(target(truth)));
        }
        fit(&x, &y, &CHANCE, Loss::Logistic)
    };
    Ok(ChanceModel {
        rain: forest(|t| t.rain),
        thunder: forest(|t| t.thunder),
        echo: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn derivative(data: &[(f64, f64)], s: f64) -> f64 {
        data.iter().map(|&(z, y)| y - 1. / (1. + (-z - s).exp())).sum::<f64>() - s
    }
    #[test]
    fn extreme_offset_finishes_at_the_unique_stationary_point() {
        assert_eq!(shift(&[]), 0.);
        let logit = (1_f64 / 9999.).ln();
        let data: Vec<_> = (0..100).map(|i| (logit, (i % 2) as f64)).collect();
        let mirror: Vec<_> = data.iter().map(|&(z, y)| (-z, 1. - y)).collect();
        // Reproduce the previous algorithm exactly on these artificial inputs.
        let mut old = 0.;
        for _ in 0..25 {
            let (mut slope, mut curvature) = (-old, 1.);
            for &(odds, outcome) in &data {
                let p = 1. / (1. + (-odds - old).exp());
                slope += outcome - p;
                curvature += p * (1. - p);
            }
            old += slope / curvature;
        }
        let new = shift(&data);
        eprintln!(
            "offset old={old} residual={} repaired={new} residual={}",
            derivative(&data, old),
            derivative(&data, new)
        );
        assert!(derivative(&data, old).abs() > 90.);
        assert!(0. < new && new < 10.);
        assert!(derivative(&data, new).abs() < 1e-8);
        assert!(derivative(&mirror, shift(&mirror)).abs() < 1e-8);
        assert!((new + shift(&mirror)).abs() < 1e-12);
        for y in [0., 1.] {
            let labels = vec![(logit, y); 100];
            assert!(derivative(&labels, shift(&labels)).abs() < 1e-8);
        }
    }
}
