//! Possible days: a forecast plus the errors of past days, hour after hour as they came.
//!
//! The highest of 24 uncertain hours is higher than the highest of 24 forecasts, and by how much depends on how long
//! the errors last. No formula is needed for that: put the errors of many real days on top of the forecast, take the
//! maximum of each of these days, and look at how they spread.

use super::workshop::Estimate;
use crate::features::daily::{Extreme, MIN_HOURS};

/// More days than this change nothing.
const LIMIT: usize = 200;

/// Errors of past days in spreads, from local midnight on.
#[derive(Debug, Clone)]
pub struct Paths(Vec<[f32; 24]>);

impl Paths {
    pub fn new(days: Vec<[f32; 24]>) -> Self {
        let n = days.len().min(LIMIT);
        Self((0..n).map(|k| days[k * days.len() / n]).collect())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The extreme of a day that nine in ten, five in ten and one in ten of the possible days exceed. Hours that were
    /// measured have no spread. NaN when too few hours are known.
    pub fn extreme(&self, day: &[Estimate], side: Extreme) -> [f32; 3] {
        let of = |errors: &[f32; 24]| {
            let hour = |(h, e): (usize, &Estimate)| e.value + e.spread * errors[h.min(23)];
            side.of(day.iter().enumerate().map(hour), MIN_HOURS)
        };
        let mut all: Vec<f32> = if self.is_empty() {
            vec![of(&[0.0; 24])]
        } else {
            self.0.iter().map(of).collect()
        };
        all.sort_by(f32::total_cmp);
        [0.1, 0.5, 0.9].map(|q| {
            let at = q * (all.len() - 1) as f32;
            let (low, high) = (all[at as usize], all[at.ceil() as usize]);
            low + (high - low) * at.fract()
        })
    }
}
