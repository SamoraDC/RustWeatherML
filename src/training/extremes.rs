//! Teaches what the extreme of an hourly forecast misses to say about the extreme of the day.

use super::{forward::History, parallel};
use crate::{
    clock::Hour,
    data::{CitySeries, LEADS},
    features::{
        daily::{self, Daily, Extreme},
        hourly::Hourly,
    },
    models::{
        bundle::ExtremeModel,
        gbdt::{fit, Columns, Loss, Params},
        workshop::Estimate,
    },
    stations::STATIONS,
};
use std::{array::from_fn, ops::Range};

const TREES: Params = Params {
    trees: 400,
    learning_rate: 0.03,
    leaves: 15,
    min_leaf: 80.0,
    l2: 20.0,
    rows: 0.7,
    columns: 0.6,
};
/// Days that a station needs to have half of the say about what it lacks.
const PATIENCE: f64 = 20.0;

/// One day of one station.
#[derive(Debug, Clone)]
pub struct Case {
    pub city: usize,
    /// The extreme that half of the possible days exceed, minus the extreme of the hourly forecast.
    pub gap: f32,
    /// What was measured, minus the extreme of the hourly forecast.
    pub miss: f32,
}

/// Least squares for `miss = surplus · gap + offset[city]`; stations with few days are drawn towards the others.
pub fn offsets(cases: &[Case], cities: usize) -> (f32, Vec<f32>) {
    let mut sums = vec![[0.0f64; 3]; cities];
    for c in cases {
        let of = &mut sums[c.city];
        [1.0, f64::from(c.gap), f64::from(c.miss)]
            .iter()
            .zip(of)
            .for_each(|(v, sum)| *sum += v);
    }
    let away = |c: &Case| {
        let [n, gap, miss] = sums[c.city];
        (f64::from(c.gap) - gap / n, f64::from(c.miss) - miss / n)
    };
    let (both, own) = cases
        .iter()
        .map(away)
        .fold((0.0, 0.0), |(both, own), (g, m)| (both + g * m, own + g * g));
    let surplus = if own > 0.0 { both / own } else { 0.0 };
    let lacks = |[n, gap, miss]: &[f64; 3]| (*n > 0.0).then(|| (miss - surplus * gap) / n);
    let known: Vec<f64> = sums.iter().filter_map(lacks).collect();
    let usual = known.iter().sum::<f64>() / known.len().max(1) as f64;
    let offset = |sum: &[f64; 3]| usual + lacks(sum).map_or(0.0, |own| (own - usual) * sum[0] / (sum[0] + PATIENCE));
    (surplus as f32, sums.iter().map(|sum| offset(sum) as f32).collect())
}

/// A secondary fit may learn only from whole, forward-predicted days.
/// Its hypothetical residual paths also stop before the relevant block.
pub fn fit_extreme(
    cities: &[CitySeries],
    forecasts: &[Vec<[Estimate; LEADS]>],
    history: &[History],
    honest: Range<Hour>,
    side: Extreme,
    threads: usize,
) -> anyhow::Result<ExtremeModel> {
    struct Lesson {
        x: [f32; daily::N],
        miss: f32,
        /// The lead and the case, for honest days.
        case: Option<(usize, Case)>,
    }
    let numbers: Vec<usize> = (0..cities.len()).collect();
    let lessons = parallel(&numbers, threads, |&city| {
        let series = &cities[city];
        let hourly = Hourly::new(city, &STATIONS[city], series);
        let daily = Daily::new(&hourly, &forecasts[city]);
        let mut lessons = Vec::new();
        for (d, day) in daily.days().iter().enumerate() {
            let first = series.hour(day.hours.start);
            let Some(prefix) = history.iter().find(|stage| stage.hours.contains(&first)) else {
                continue;
            };
            let truth = daily.truth(d).of(side);
            if first < honest.start
                || !day.complete(series, STATIONS[city].tz)
                || !truth.is_finite()
                || series.hour(day.hours.end - 1) >= honest.end
            {
                continue;
            }
            for lead in 0..LEADS {
                let Some(row) = daily.row(d, lead, side) else { continue };
                let miss = truth - row.base;
                let case = (!prefix.paths[lead].is_empty()).then(|| {
                    let [_, middle, _] = prefix.paths[lead].extreme(&daily.hours(d, lead), side);
                    (
                        lead,
                        Case {
                            city,
                            gap: middle - row.base,
                            miss,
                        },
                    )
                });
                lessons.push(Lesson { x: row.x, miss, case });
            }
        }
        lessons
    });
    let (mut x, mut y) = (Columns::with_capacity(0, daily::N), Vec::new());
    let mut cases: [Vec<Case>; LEADS] = Default::default();
    for lesson in lessons.into_iter().flatten() {
        x.push(&lesson.x);
        y.push(f64::from(lesson.miss));
        cases.iter_mut().enumerate().for_each(|(lead, cases)| {
            cases.extend(
                lesson
                    .case
                    .iter()
                    .filter(|(l, c)| *l == lead && !c.gap.is_nan())
                    .map(|(_, c)| c.clone()),
            );
        });
    }
    let found = cases.map(|cases| offsets(&cases, cities.len()));
    anyhow::ensure!(
        !y.is_empty() && y.iter().all(|v| v.is_finite()),
        "no usable daily target or invalid extreme"
    );
    Ok(ExtremeModel {
        forest: fit(&x, &y, &TREES, Loss::Squared),
        surplus: from_fn(|lead| found[lead].0),
        offset: numbers
            .iter()
            .map(|city| from_fn(|lead| found[lead].1[*city]))
            .collect(),
    })
}
