//! The quality gate of the monthly refit.

mod common;

use common::metrics;
use rust_weather_ml::production::metrics::{Comparison, Metrics, OURS, PLAIN};

fn change(edit: impl Fn(&mut Metrics)) -> Result<(), String> {
    let mut m = metrics();
    edit(&mut m);
    m.worth_shipping().map_err(|e| e.to_string())
}

fn row<'a>(list: &'a mut [Comparison], name: &str) -> &'a mut Comparison {
    list.iter_mut().find(|c| c.name == name).unwrap()
}

#[test]
fn models_that_do_not_clearly_beat_the_weather_models_are_not_shipped() {
    assert_eq!(change(|_| ()), Ok(()));

    let tie = change(|m| {
        let plain = row(&mut m.hourly, PLAIN).scores;
        row(&mut m.hourly, OURS).scores[1][2] = plain[1][2];
    });
    assert!(tie.unwrap_err().contains("temperature"), "one bad cell is enough");

    let soaked = change(|m| m.rain.day[0].scores[0][0].as_mut().unwrap().brier = 0.5);
    assert!(soaked.unwrap_err().contains("rain"));
}

#[test]
fn the_gate_looks_rows_up_by_name() {
    let extra = change(|m| {
        let better = Comparison {
            name: "Teacher alone".into(),
            scores: row(&mut m.hourly, OURS).scores,
        };
        m.hourly.insert(1, better);
    });
    assert_eq!(extra, Ok(()));
    assert!(
        change(|m| m.hourly.retain(|c| c.name != PLAIN)).is_err(),
        "nothing to compare with"
    );
}

#[test]
fn missing_rows_or_mismatched_weather_are_not_evidence_of_improvement() {
    assert!(change(|m| row(&mut m.hourly, OURS).scores[0][0].as_mut().unwrap().n -= 1).is_err());
    assert!(change(|m| row(&mut m.hourly, OURS).scores[0][0].as_mut().unwrap().rmse = -1.).is_err());
    assert!(change(|m| m.rain.day[0].scores[0][0].as_mut().unwrap().frequency = 0.99).is_err());
    assert!(change(|m| {
        let duplicate = row(&mut m.hourly, PLAIN).clone();
        m.hourly.push(duplicate)
    })
    .is_err());
}
