//! Inputs of the shared network, against the code of the study (tests/fixtures/raw.json).

#[path = "common/city.rs"]
mod artificial;

use artificial::{city, spoil, HOURS};
use rust_weather_ml::{
    data::{observations::Obs, LEADS, N_MODELS},
    features::raw::{names, Raw, N},
    stations::STATIONS,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    names: Vec<String>,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Row {
    hour: usize,
    lead: usize,
    x: Vec<Option<f32>>,
}

#[track_caller]
fn same(expected: &[Option<f32>], row: &[f32], place: &str) {
    for ((e, r), name) in expected.iter().zip(row).zip(names()) {
        let e = e.unwrap_or(f32::NAN);
        assert!(
            (e.is_nan() && r.is_nan()) || (e - r).abs() < 2e-3,
            "{name} {place}: {r} instead of {e}"
        );
    }
}

#[test]
fn equals_the_inputs_of_the_study() {
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/raw.json")).unwrap();
    assert_eq!(names(), fixture.names);
    assert_eq!(names().len(), N);
    let city = city();
    let raw = Raw::new(&STATIONS[0], &city, None);
    for Row { hour, lead, x } in &fixture.rows {
        let row = raw.row(*hour, *lead).expect("there are models at every hour");
        same(x, &row, &format!("hour {hour} lead {lead}"));
    }
}

/// A forecast for hour `j`, `l + 1` days ahead, comes from a run that started `24 (l + 1)` hours before `j`.
#[test]
fn nothing_after_the_moment_of_issue_changes_an_input() {
    let before = city();
    for lead in 0..LEADS {
        let hour = 2000;
        let issued = hour - 24 * (lead + 1);
        let mut after = before.clone();
        after.obs[issued + 1..].fill(Obs::MISSING);
        for j in 0..HOURS {
            for l in (0..LEADS).filter(|l| j > issued + 24 * (l + 1)) {
                spoil(&mut after, j, l);
            }
        }
        let [a, b] = [&before, &after].map(|c| Raw::new(&STATIONS[0], c, None).row(hour, lead).unwrap());
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "lead {lead}");
    }
}

/// The weather of past hours is read from the newest run of the time. What was forecast two and three days ahead only
/// tells how forecasts of that age err at this station.
#[test]
fn older_forecasts_of_past_hours_only_tell_their_errors() {
    let whole = city();
    let now = 1990;
    let mut other = whole.clone();
    for j in 0..=now {
        (1..LEADS).for_each(|l| spoil(&mut other, j, l));
    }
    let [whole, other] = [&whole, &other].map(|c| Raw::new(&STATIONS[0], c, None));
    let names = names();
    let of_errors = |k: usize| names[k].starts_with("mem_") || names[k].starts_with("err_");
    for hour in now + 1..=now + 24 * LEADS {
        let lead = (hour - now - 1) / 24;
        let [a, b] = [&whole, &other].map(|raw| raw.row(hour, lead).unwrap().map(f32::to_bits));
        for k in 0..N {
            let differs = a[k] != b[k];
            assert_eq!(
                differs,
                lead > 0 && of_errors(k),
                "{} hour {hour} lead {lead}",
                names[k]
            );
        }
    }
}

#[test]
fn an_hour_without_any_model_has_no_inputs() {
    let mut city = city();
    city.temp[1800][1] = [f32::NAN; N_MODELS];
    let raw = Raw::new(&STATIONS[0], &city, None);
    assert!(raw.row(1800, 1).is_none());
    assert!(raw.row(1800, 0).is_some());
}

/// The live job downloads two months, but the slowest memory reaches further back: what is older travels in the bundle.
#[test]
fn a_short_download_continues_from_the_stored_past() {
    let whole = city();
    let long = Raw::new(&STATIONS[0], &whole, None);
    let cut = 1500;
    let recent = whole.since(whole.hour(cut));
    let stored = long.past(1700);
    let short = Raw::new(&STATIONS[0], &recent, Some(&stored));
    let forgetful = Raw::new(&STATIONS[0], &recent, None);
    let mut lost = 0.0f32;
    for lead in 0..LEADS {
        for hour in [1900, 2100, 2399] {
            let expected = long.row(hour, lead).unwrap();
            let row = short.row(hour - cut, lead).unwrap();
            same(&expected.map(Some), &row, &format!("hour {hour} lead {lead}"));
            let without = forgetful.row(hour - cut, lead).unwrap();
            lost = lost.max((without[13] - expected[13]).abs());
        }
    }
    assert!(lost > 1e-3, "the test city must need its past, difference {lost}");
}

/// If nobody refreshed the bundle for months, the stored past fades as if the station had been silent.
#[test]
fn a_past_older_than_the_download_fades() {
    let mut whole = city();
    whole.obs[1100..].fill(Obs::MISSING);
    let long = Raw::new(&STATIONS[0], &whole, None);
    let cut = 1500;
    let recent = whole.since(whole.hour(cut));
    let short = Raw::new(&STATIONS[0], &recent, Some(&long.past(1199)));
    for lead in 0..LEADS {
        let expected = long.row(2300, lead).unwrap();
        let row = short.row(2300 - cut, lead).unwrap();
        same(&expected.map(Some), &row, &format!("lead {lead}"));
    }
}
