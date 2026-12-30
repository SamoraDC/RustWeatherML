//! The first hours after a station report.
//!
//! Errors last: a forecast that is two degrees too cold now will still be too cold in an hour. How much of the errors
//! of the last day comes back, and when, depends on the time of the day, because the sun rebuilds the lowest layer of
//! the air every morning.

use serde::{Deserialize, Serialize};

/// Hours after a report in which it still says something.
pub const REACH: usize = 24;
/// What is remembered of the last day: the newest error; the mean of the two before it; of the four before those; the
/// error one day before the hour of interest; the mean of the whole day.
pub const SUMMARIES: usize = 5;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Nowcast {
    /// `[hours after the report - 1][solar hour of the report][summary]`.
    pub weights: Vec<[[f32; SUMMARIES]; 24]>,
    /// Part of the spread that is left, `[hours after the report - 1]`.
    pub left: Vec<f32>,
}

/// The errors up to position `last` as seen from `ahead` hours later. What is not known counts as no error.
pub fn summaries(errors: &[f32], last: usize, ahead: usize) -> [f32; SUMMARIES] {
    let mean = |from: usize, to: usize, least: usize| {
        let known = (from..to)
            .filter_map(|back| Some(errors[last.checked_sub(back)?]))
            .filter(|e| !e.is_nan());
        let (sum, n) = known.fold((0.0, 0), |(sum, n), e| (sum + e, n + 1));
        if n >= least {
            Some(sum / n as f32)
        } else {
            None
        }
    };
    let newest = mean(0, 1, 1);
    let yesterday = REACH.checked_sub(ahead).and_then(|back| mean(back, back + 1, 1));
    let all = [
        newest,
        mean(1, 3, 1).or(newest),
        mean(3, 7, 1),
        yesterday,
        mean(0, 24, 8),
    ];
    all.map(|v| v.unwrap_or(0.0))
}

impl Nowcast {
    /// What the errors up to position `last`, the newest one that is known, say about the hour `ahead` hours later:
    /// its expected error and the part of its spread that is left. `solar` is the solar hour of the report.
    pub fn after(&self, errors: &[f32], last: usize, solar: usize, ahead: usize) -> (f32, f32) {
        match ahead {
            0 => (errors[last], 0.0),
            1..=REACH => {
                let seen = summaries(errors, last, ahead);
                let shift = seen
                    .iter()
                    .zip(&self.weights[ahead - 1][solar])
                    .map(|(x, w)| x * w)
                    .sum();
                (shift, self.left[ahead - 1])
            }
            _ => (0.0, 1.0),
        }
    }
}
