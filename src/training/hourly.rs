//! Teacher and students for the hourly temperature.

use crate::{
    clock::Hour,
    data::{CitySeries, LEADS},
    features::hourly::{Hourly, N},
    models::{
        bundle::HourlyModel,
        gbdt::{fit_rows, Columns, Loss, Params},
    },
    stations::STATIONS,
};
use rayon::prelude::*;

/// Exclusive gap before the first target of a block.
pub const BEFORE: Hour = 7 * 24;

/// The teacher sees every city and learns the errors NWP models make everywhere.
const TEACHER: Params = Params {
    trees: 500,
    learning_rate: 0.05,
    leaves: 63,
    min_leaf: 300.0,
    l2: 5.0,
    rows: 0.7,
    columns: 0.7,
};

/// A student sees one city and learns, gently, what the teacher still gets wrong there.
const STUDENT: Params = Params {
    trees: 150,
    learning_rate: 0.02,
    leaves: 15,
    min_leaf: 300.0,
    l2: 50.0,
    rows: 0.7,
    columns: 0.7,
};

#[derive(Debug, Clone, Copy)]
pub struct Key {
    pub city: usize,
    pub lead: usize,
    pub hour: Hour,
}

/// One row per city, hour and lead that has a forecast.
pub struct Table {
    pub keys: Vec<Key>,
    pub x: Columns,
    /// Observed minus multi-model mean: what the trees must predict. NaN without an observation.
    pub y: Vec<f64>,
}

impl Table {
    pub fn build(cities: &[CitySeries]) -> Self {
        let parts: Vec<_> = cities
            .par_iter()
            .enumerate()
            .map(|(city, series)| {
                let features = Hourly::new(city, &STATIONS[city], series);
                let mut rows = Vec::new();
                for i in 0..series.len() {
                    let observed = series.obs[i].temp;
                    for lead in 0..LEADS {
                        if let Some(row) = features.row(i, lead) {
                            rows.push((
                                Key {
                                    city,
                                    lead,
                                    hour: series.hour(i),
                                },
                                row,
                                observed - features.mean(i, lead),
                            ));
                        }
                    }
                }
                rows
            })
            .collect();
        let total = parts.iter().map(Vec::len).sum();
        let mut table = Self {
            keys: Vec::with_capacity(total),
            x: Columns::with_capacity(total, N),
            y: Vec::with_capacity(total),
        };
        for (key, row, y) in parts.into_iter().flatten() {
            table.keys.push(key);
            table.x.push(&row);
            table.y.push(f64::from(y));
        }
        table
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Multi-model mean of a row: the baseline its correction is added to.
    pub fn mean(&self, row: usize) -> f32 {
        self.x.get(row, 1)
    }

    pub fn select(&self, keep: impl Fn(&Key) -> bool) -> Vec<u32> {
        (0..self.len() as u32)
            .filter(|&r| keep(&self.keys[r as usize]))
            .collect()
    }

    /// Like `select`, limited to rows whose true value is known.
    pub fn labelled(&self, keep: impl Fn(&Key) -> bool) -> Vec<u32> {
        (0..self.len() as u32)
            .filter(|&r| !self.y[r as usize].is_nan() && keep(&self.keys[r as usize]))
            .collect()
    }
}

/// Rows to fit on and rows to predict.
pub struct Fold {
    pub fit: Vec<u32>,
    pub predict: Vec<u32>,
}

/// Describe the past-only partitions of an existing table. The first fold
/// has no training rows. Do not fill it with forecasts fitted in the future.
/// For a real fit use the calendar and physically truncated grids below.
pub fn folds(table: &Table, k: usize, until: Hour) -> Vec<Fold> {
    if k == 0 || table.is_empty() {
        return Vec::new();
    }
    let first = table.keys.iter().map(|k| k.hour).min().unwrap_or(0);
    let last = until.min(table.keys.iter().map(|k| k.hour).max().unwrap_or(0) + 1);
    let edge = |i: usize| first + (last - first) * i as Hour / k as Hour;
    (0..k)
        .map(|i| {
            let (lo, hi) = (edge(i), edge(i + 1));
            Fold {
                fit: table.labelled(|key| key.hour < lo.saturating_sub(BEFORE)),
                predict: table.select(|key| (lo..hi).contains(&key.hour)),
            }
        })
        .collect()
}

/// Fits the teacher on `rows`, then one student for each city marked `active`.
pub fn fit_hourly(table: &Table, rows: &[u32], active: &[bool]) -> HourlyModel {
    let teacher = fit_rows(&table.x, &table.y, rows, &TEACHER, Loss::Squared);
    let mut model = HourlyModel {
        teacher,
        students: vec![None; active.len()],
    };
    if active.contains(&true) {
        let taught = table.x.predict(&model.teacher);
        let rest: Vec<f64> = table.y.iter().zip(&taught).map(|(y, t)| y - f64::from(*t)).collect();
        for (city, _) in active.iter().enumerate().filter(|(_, on)| **on) {
            let own: Vec<u32> = rows
                .iter()
                .copied()
                .filter(|&r| table.keys[r as usize].city == city)
                .collect();
            if !own.is_empty() {
                model.students[city] = Some(fit_rows(&table.x, &rest, &own, &STUDENT, Loss::Squared));
            }
        }
    }
    model
}

/// A prospective teacher for a fixed block. Do not build a global scaler, bin table
/// or set of labels first. Data in the embargo and the block never cross the boundary.
pub fn chronological(cities: &[CitySeries], from: Hour) -> anyhow::Result<HourlyModel> {
    anyhow::ensure!(cities.len() == STATIONS.len(), "incomplete chronological grid");
    prospective(cities, from, false)
}

pub(crate) fn prospective(cities: &[CitySeries], from: Hour, students: bool) -> anyhow::Result<HourlyModel> {
    use anyhow::ensure;
    let stop = from
        .checked_sub(BEFORE)
        .ok_or_else(|| anyhow::anyhow!("invalid block start"))?;
    ensure!(
        !cities.is_empty()
            && cities.len() <= STATIONS.len()
            && cities.iter().all(|c| c.start < stop && c.hour(c.len()) >= stop),
        "incomplete chronological prefix"
    );
    let train: Vec<_> = cities.iter().map(|c| c.before(stop)).collect();
    let table = Table::build(&train);
    ensure!(table.keys.iter().all(|k| k.hour < stop), "future data entered fit");
    let rows = table.labelled(|_| true);
    ensure!(!rows.is_empty(), "no eligible past labels");
    Ok(fit_hourly(&table, &rows, &vec![students; cities.len()]))
}
