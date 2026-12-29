//! The numbers of a small random network. The study draws the same ones to compute the answers in `tests/fixtures`.

use rust_weather_ml::models::{master::plan, numeric::Dice};

/// `slow` and `worth` are the logarithms of the daily forgetting and of the worth of one observed hour.
pub fn numbers(inputs: usize, seed: u64, slow: f32, worth: f32) -> Vec<f32> {
    let mut dice = Dice::new(seed);
    let weights = (0..plan(inputs)[8].start).map(|_| 0.2 * (dice.unit() - 0.5));
    weights.chain([slow, worth]).collect()
}
