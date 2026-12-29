//! The network shared by every station.
//!
//! It is small on purpose: two hidden layers and a linear path. For the weather of one hour it gives a baseline
//! correction, the directions in which stations differ from each other, and how predictable the hour is. What a given
//! station does with the directions is learned online by [`Memory`], in closed form.

use super::{
    apprentice::{Memory, Recall},
    numeric::{exp, sigmoid, softplus},
};
use serde::{Deserialize, Serialize};
use std::{array::from_fn, ops::Range};

/// Units of each hidden layer.
pub const WIDTH: usize = 64;
/// Length of the directions, which is the size of a station's memory.
pub const DIRECTIONS: usize = 32;
/// Answers of the hidden layers: baseline, spread, directions.
pub const DEEP: usize = 2 + DIRECTIONS;
/// Answers of the linear path: baseline, directions.
pub const SKIP: usize = 1 + DIRECTIONS;
/// Inputs are held within this many standard deviations.
const LIMIT: f32 = 5.0;
/// Makes the softplus of zero equal one.
pub const SHIFT: f32 = 0.5413;
/// Smallest spread the network can promise, in its own units.
pub const FLOOR: f32 = 0.05;

/// Where each part lives in the list of learned numbers: weights (one row per input) and offsets of the first layer,
/// the second layer, the answers and the linear path; then the logarithms of the daily forgetting and of the worth of
/// one observed hour.
pub fn plan(inputs: usize) -> [Range<usize>; 10] {
    let (w, d, s) = (WIDTH, DEEP, SKIP);
    let mut end = 0;
    [inputs * w, w, w * w, w, w * d, d, inputs * s, s, 1, 1].map(|size| {
        end += size;
        end - size..end
    })
}

/// `offsets + Σ xᵢ · weightsᵢ`
#[inline(always)]
pub(crate) fn mix<const N: usize>(x: &[f32], weights: &[f32], offsets: &[f32]) -> [f32; N] {
    let mut y: [f32; N] = offsets.try_into().expect("one offset per answer");
    for (x, w) in x.iter().zip(weights.as_chunks::<N>().0) {
        for k in 0..N {
            y[k] += x * w[k];
        }
    }
    y
}

/// The bend of the hidden units, a smooth version of "nothing below zero".
#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// What turns inputs into standard deviations, and the answers of the network into °C.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scales {
    pub mean: Vec<f32>,
    /// Zero only for a column absent throughout the fitting reference window.
    pub scale: Vec<f32>,
    /// Physical size of one unit of the network's output.
    pub unit: f64,
}

impl Scales {
    /// The inputs in standard deviations. Missing values count as average.
    pub fn apply(&self, row: &[f32]) -> Vec<f32> {
        assert_eq!(row.len(), self.mean.len(), "row of the wrong length");
        row.iter()
            .zip(self.mean.iter().zip(&self.scale))
            .map(|(v, (mean, scale))| if *scale == 0.0 { 0.0 } else { (v - mean) / scale })
            .map(|z| if z.is_finite() { z.clamp(-LIMIT, LIMIT) } else { 0.0 })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Master {
    /// Names of the inputs, in order.
    pub inputs: Vec<String>,
    pub scales: Scales,
    /// Everything that was learned, laid out by [`plan`].
    numbers: Vec<f32>,
}

/// The weather of one hour as the network sees it.
#[derive(Debug, Clone)]
pub struct View {
    baseline: f64,
    direction: [f32; DIRECTIONS],
    spread: f64,
    unit: f64,
    /// How much one observed hour counts for the memory.
    worth: f64,
}

impl Master {
    pub fn new(inputs: Vec<String>, scales: Scales, numbers: Vec<f32>) -> Self {
        assert!(
            [&scales.mean, &scales.scale].iter().all(|v| v.len() == inputs.len()),
            "one mean and scale per input"
        );
        assert_eq!(numbers.len(), plan(inputs.len())[9].end, "a network of another size");
        Self {
            inputs,
            scales,
            numbers,
        }
    }

    pub(crate) fn valid(&self, expected: &[String]) -> bool {
        let s = &self.scales;
        self.inputs == expected
            && s.mean.len() == expected.len()
            && s.scale.len() == expected.len()
            && s.unit > 0.
            && s.unit.is_finite()
            && s.mean.iter().all(|x| x.is_finite())
            && s.scale.iter().zip(expected).zip(&s.mean).all(|((&x, name), &center)| {
                x.is_finite() && (x > 0. || (x == 0. && center == 0. && name == "d_ecmwf_aifs025_single"))
            })
            && self.numbers.len() == plan(expected.len())[9].end
            && self.numbers.iter().all(|x| x.is_finite())
    }

    /// The learned numbers, laid out by [`plan`].
    pub fn numbers(&self) -> &[f32] {
        &self.numbers
    }

    /// The same network after more lessons.
    pub fn with(&self, numbers: Vec<f32>) -> Self {
        Self::new(self.inputs.clone(), self.scales.clone(), numbers)
    }

    /// Length of the directions, which is the size of a station's memory.
    pub fn directions(&self) -> usize {
        DIRECTIONS
    }

    /// Part of the memory that survives one day.
    pub fn keep(&self) -> f64 {
        f64::from(exp(-exp(self.numbers[self.numbers.len() - 2])))
    }

    /// Reads one row of inputs.
    pub fn look(&self, row: &[f32]) -> View {
        let x = self.scales.apply(row);
        let [first, first_at, second, second_at, out, out_at, skip, skip_at, _, worth] =
            plan(x.len()).map(|part| &self.numbers[part]);
        let hidden = mix::<WIDTH>(&x, first, first_at).map(silu);
        let deeper = mix::<WIDTH>(&hidden, second, second_at).map(silu);
        let hidden: [f32; WIDTH] = from_fn(|k| hidden[k] + deeper[k]);
        let deep = mix::<DEEP>(&hidden, out, out_at);
        let skip = mix::<SKIP>(&x, skip, skip_at);
        View {
            baseline: f64::from(deep[0] + skip[0]),
            direction: from_fn(|k| deep[2 + k] + skip[1 + k]),
            spread: f64::from(softplus(deep[1] + SHIFT) + FLOOR),
            unit: self.scales.unit,
            worth: f64::from(exp(worth[0])),
        }
    }
}

impl View {
    /// Tells a station what happened at this hour. `share` is the part of an observation this row stands for: 1 for
    /// one row every three hours, as in training, and 1/3 for hourly rows.
    pub fn teach(&self, memory: &mut Memory, target: f64, share: f64) {
        let weight = self.worth * share / (self.spread * self.spread);
        memory.learn(&self.direction, weight, target / self.unit - self.baseline);
    }

    /// Mean and standard deviation of the target for a station.
    pub fn forecast(&self, station: &Recall) -> (f64, f64) {
        let (correction, doubt) = station.correct(&self.direction);
        // Two sources of error that add up: the weather itself, and not knowing the station yet.
        let spread = (self.spread * self.spread + doubt).sqrt();
        ((self.baseline + correction) * self.unit, spread * self.unit)
    }
}
