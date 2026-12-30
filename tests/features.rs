//! The same feature code feeds training and the live forecast; these tests pin its meaning.

use rust_weather_ml::{
    clock::parse_hour,
    data::{CitySeries, CLOUD, LEADS, N_MODELS, WIND, WIND_DIR},
    features::hourly::{names, Hourly},
    stations::STATIONS,
};

const DAYS: usize = 60;

/// 60 days in which every model says 20 °C and the station reads 20 °C + `error(hour index)`.
fn series(error: impl Fn(usize) -> f32) -> CitySeries {
    let mut s = CitySeries::new(parse_hour("2026-01-01T00:00").unwrap(), DAYS * 24);
    for i in 0..s.len() {
        s.temp[i] = [[20.0; N_MODELS]; LEADS];
        s.obs[i].temp = 20.0 + error(i);
    }
    s
}

fn feature(row: &[f32], name: &str) -> f32 {
    row[names()
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("no feature {name}"))]
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn every_feature_has_a_unique_name() {
    let s = series(|_| 0.0);
    let row = Hourly::new(0, &STATIONS[0], &s).row(1000, 0).unwrap();
    let mut n = names();
    assert_eq!(n.len(), row.len());
    n.sort();
    n.dedup();
    assert_eq!(n.len(), row.len());
}

#[test]
fn rows_never_depend_on_observations_from_after_the_forecast_was_issued() {
    let i = 50 * 24 + 15;
    for lead in 0..LEADS {
        let honest = series(|k| (k % 7) as f32 * 0.3);
        let mut tampered = honest.clone();
        for k in i - 24 * (lead + 1) + 1..tampered.len() {
            tampered.obs[k].temp = -99.0;
        }
        let row = |s: &CitySeries| bits(&Hourly::new(0, &STATIONS[0], s).row(i, lead).unwrap());
        assert_eq!(row(&honest), row(&tampered), "lead {} looked into the future", lead + 1);
        tampered.obs[i - 24 * (lead + 1)].temp = 99.0;
        assert_ne!(
            row(&honest),
            row(&tampered),
            "lead {} ignores the newest usable error",
            lead + 1
        );
    }
}

#[test]
fn same_hour_bias_is_exact_even_when_days_of_data_are_missing() {
    // Regression for v2, where a gap in the table silently shifted every later "24 h ago".
    let mut s = series(|i| if i % 24 == 15 { 2.0 } else { 0.0 });
    for i in 30 * 24..41 * 24 + 5 {
        s.obs[i].temp = f32::NAN;
        s.temp[i] = [[f32::NAN; N_MODELS]; LEADS];
    }
    let h = Hourly::new(0, &STATIONS[0], &s);
    let at = |i: usize, name: &str| feature(&h.row(i, 0).unwrap(), name);
    assert_eq!(at(50 * 24 + 15, "bias_28d"), 2.0);
    assert_eq!(at(50 * 24 + 16, "bias_28d"), 0.0);
    assert_eq!(at(50 * 24 + 15, "bias_28d_jma"), 2.0);
    assert!(
        at(42 * 24, "dt24").is_nan(),
        "yesterday is missing, so the change since yesterday is unknown"
    );
}

#[test]
fn consensus_ignores_missing_models() {
    let mut s = series(|_| 0.0);
    s.temp[1000][0] = [10.0, 14.0, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN];
    let row = Hourly::new(0, &STATIONS[0], &s).row(1000, 0).unwrap();
    assert_eq!(
        (feature(&row, "mean"), feature(&row, "range"), feature(&row, "models")),
        (12.0, 4.0, 2.0)
    );
    assert_eq!(feature(&row, "d_ecmwf"), -2.0);
    assert!(feature(&row, "d_icon").is_nan());
    s.temp[1000][0] = [f32::NAN; N_MODELS];
    assert!(
        Hourly::new(0, &STATIONS[0], &s).row(1000, 0).is_none(),
        "no model, no forecast"
    );
}

#[test]
fn seasons_and_solar_time_mean_the_same_thing_in_both_hemispheres() {
    let mut south = CitySeries::new(parse_hour("2026-01-15T15:00").unwrap(), 1);
    let mut north = CitySeries::new(parse_hour("2026-07-16T12:00").unwrap(), 1);
    south.temp[0] = [[20.0; N_MODELS]; LEADS];
    north.temp[0] = [[20.0; N_MODELS]; LEADS];
    let sp = Hourly::new(0, &STATIONS[0], &south).row(0, 0).unwrap();
    let london = Hourly::new(6, &STATIONS[6], &north).row(0, 0).unwrap();
    assert!((feature(&sp, "season_cos") - feature(&london, "season_cos")).abs() < 0.02);
    assert!(
        (feature(&sp, "solar_hour") - 11.89).abs() < 0.01,
        "15:00 UTC is just before solar noon in São Paulo"
    );
}

#[test]
fn wind_direction_becomes_components_and_absent_drivers_stay_missing() {
    let mut s = series(|_| 0.0);
    s.phys[1000][0][WIND] = 10.0;
    s.phys[1000][0][WIND_DIR] = 270.0;
    let row = Hourly::new(0, &STATIONS[0], &s).row(1000, 0).unwrap();
    assert!(
        (feature(&row, "wind_u") - 10.0).abs() < 1e-4,
        "a westerly blows towards the east"
    );
    assert!(feature(&row, "wind_v").abs() < 1e-4);
    assert!(s.phys[1000][0][CLOUD].is_nan() && feature(&row, "cloud").is_nan());
}

#[test]
fn delayed_forecasts_cannot_read_the_last_unavailable_report_in_any_input() {
    use rust_weather_ml::features::raw::Raw;
    let i = 50 * 24 + 15;
    for lead in 0..LEADS {
        for lag in [1u8, 2, 23, 24] {
            let honest = series(|k| (k % 7) as f32 * 0.3).with_report_delay(lag);
            let mut tampered = honest.clone();
            let last = i - 24 * (lead + 1) - usize::from(lag);
            for v in &mut tampered.obs[last + 1..] {
                v.temp = -50.;
            }
            let one = |s: &CitySeries| bits(&Hourly::new(0, &STATIONS[0], s).row(i, lead).unwrap());
            let two = |s: &CitySeries| bits(&Raw::new(&STATIONS[0], s, None).row(i, lead).unwrap());
            assert_eq!(one(&honest), one(&tampered), "hourly {lead} {lag}");
            assert_eq!(two(&honest), two(&tampered), "raw {lead} {lag}");
            tampered.obs[last].temp = 55.;
            assert_ne!(one(&honest), one(&tampered));
            assert_ne!(two(&honest), two(&tampered));
        }
    }
}
