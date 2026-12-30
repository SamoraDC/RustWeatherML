//! The shared network and the apprentice together, against forecasts computed by PyTorch.

#[path = "common/network.rs"]
mod small;

use rust_weather_ml::models::{
    apprentice::Memory,
    master::{Master, Scales},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    #[serde(flatten)]
    scales: Scales,
    days: Vec<Day>,
}

#[derive(Deserialize)]
struct Day {
    rows: Vec<Vec<f32>>,
    /// `None` where the station did not report.
    target: Vec<Option<f64>>,
    mean: Vec<f64>,
    spread: Vec<f64>,
}

fn fixture() -> (Master, Vec<Day>) {
    let f: Fixture = serde_json::from_str(include_str!("fixtures/master.json")).unwrap();
    let names = (0..4).map(|k| format!("x{k}")).collect();
    (Master::new(names, f.scales, small::numbers(4, 11, -1.5, -1.2)), f.days)
}

#[test]
fn forecasts_day_after_day_like_the_training_code() {
    let (network, days) = fixture();
    let mut memory = Memory::new(network.directions());
    for (d, day) in days.iter().enumerate() {
        // The forecast of day `d` was issued when the last complete day was `d - 2`.
        if d >= 2 {
            memory.fade(network.keep());
            for (row, target) in days[d - 2].rows.iter().zip(&days[d - 2].target) {
                if let Some(target) = target {
                    network.look(row).teach(&mut memory, *target, 1.0);
                }
            }
        }
        let recall = memory.recall();
        for (h, row) in day.rows.iter().enumerate() {
            let (mean, spread) = network.look(row).forecast(&recall);
            assert!(
                (mean - day.mean[h]).abs() < 1e-5,
                "day {d} hour {h}: {mean} instead of {}",
                day.mean[h]
            );
            assert!(
                (spread - day.spread[h]).abs() < 1e-5,
                "day {d} hour {h}: {spread} instead of {}",
                day.spread[h]
            );
        }
    }
}

#[test]
fn a_missing_input_counts_as_average() {
    let (network, _) = fixture();
    let known = network.look(&[0.5, -1.0, 2.0, 0.0]);
    let missing = network.look(&[f32::NAN; 4]);
    let nobody = Memory::new(network.directions()).recall();
    assert_eq!(missing.forecast(&nobody), known.forecast(&nobody));
}

#[test]
fn absurd_inputs_are_held_at_five_deviations() {
    let (network, _) = fixture();
    let nobody = Memory::new(network.directions()).recall();
    let edge = network.look(&[10.5, -1.0, 2.0, 0.0]).forecast(&nobody);
    assert_eq!(network.look(&[1e9, -1.0, 2.0, 0.0]).forecast(&nobody), edge);
}
