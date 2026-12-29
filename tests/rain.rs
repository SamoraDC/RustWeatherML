//! Features and truth for the chance of rain in a time window.

use rust_weather_ml::{
    clock::hour_of,
    data::{CitySeries, CAPE, CLOUD, LEADS},
    features::{
        hourly::Hourly,
        rain::{names, Outcome, Rain, N},
    },
    stations::STATIONS,
};

const DAYS: usize = 40;

/// Dry forecasts and a dry station for `DAYS` days.
fn dry() -> CitySeries {
    let start = hour_of("2026-01-01T00:00:00Z".parse().unwrap());
    let mut s = CitySeries::new(start, DAYS * 24);
    for i in 0..s.len() {
        s.temp[i] = [[20.0; 7]; LEADS];
        s.precip[i] = [[0.0; 7]; LEADS];
        s.phys[i] = [[1.0; 10]; LEADS];
        s.obs[i].temp = 20.0;
        s.obs[i].rain = 0.0;
        s.obs[i].thunder = 0.0;
    }
    s
}

fn feature(row: &[f32; N], name: &str) -> f32 {
    row[names()
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("no feature {name}"))]
}

fn near(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-4, "{a} is not {b}");
}

#[test]
fn a_window_adds_up_each_model_and_counts_how_many_see_rain() {
    let mut s = dry();
    for i in 720..723 {
        s.precip[i][0][0] = 2.0;
        s.precip[i][0][1] = 0.5;
        s.phys[i][0][CAPE] = 100.0 * (i - 719) as f32;
        s.phys[i][0][CLOUD] = 60.0;
    }
    let hourly = Hourly::new(0, &STATIONS[0], &s);
    let row = Rain::new(&hourly).row(720..726, 0).unwrap();
    assert_eq!((names().len(), row.len()), (N, N));
    near(feature(&row, "hours"), 6.0);
    near(feature(&row, "mm_ecmwf"), 6.0);
    near(feature(&row, "mm_gfs"), 1.5);
    near(feature(&row, "mm_icon"), 0.0);
    near(feature(&row, "mm_mean"), 7.5 / 7.0);
    near(feature(&row, "mm_max"), 6.0);
    near(feature(&row, "wet_models"), 2.0 / 7.0);
    near(feature(&row, "wet_hours"), 0.5 * 2.0 / 7.0);
    near(feature(&row, "peak"), 2.5 / 7.0);
    near(feature(&row, "cape_max"), 300.0);
    near(feature(&row, "cloud"), 30.5);
}

#[test]
fn a_missing_model_is_ignored_and_no_model_means_no_forecast() {
    let mut s = dry();
    for i in 720..726 {
        s.precip[i][0] = [f32::NAN; 7];
        s.precip[i][0][0] = 1.0;
        s.precip[i][1] = [f32::NAN; 7];
    }
    let hourly = Hourly::new(0, &STATIONS[0], &s);
    let rain = Rain::new(&hourly);
    let row = rain.row(720..726, 0).unwrap();
    near(feature(&row, "wet_models"), 1.0);
    near(feature(&row, "mm_mean"), 6.0);
    assert!(feature(&row, "mm_gfs").is_nan());
    assert!(rain.row(720..726, 1).is_none());
    assert!(rain.row(720..720, 0).is_none());
}

#[test]
fn what_the_station_reported_later_never_reaches_the_features() {
    let mut s = dry();
    let window = 720..732;
    for lead in 0..LEADS {
        let before = Rain::new(&Hourly::new(0, &STATIONS[0], &s))
            .row(window.clone(), lead)
            .unwrap();
        // A full window is predicted at once, before the first hour.
        for i in window.start - 24 * (lead + 1)..s.len() {
            s.obs[i].rain = 1.0;
            s.obs[i].thunder = 1.0;
        }
        let after = Rain::new(&Hourly::new(0, &STATIONS[0], &s))
            .row(window.clone(), lead)
            .unwrap();
        assert_eq!(before.map(f32::to_bits), after.map(f32::to_bits), "lead {lead}");
        s = dry();
    }
}

#[test]
fn recent_weather_at_the_same_time_of_day_is_remembered() {
    let mut s = dry();
    // It rained during the same three hours one and two days before the forecast was made.
    for day in [2, 3] {
        for i in 0..3 {
            s.obs[720 - 24 * day + i].rain = 1.0;
        }
    }
    let hourly = Hourly::new(0, &STATIONS[0], &s);
    let row = Rain::new(&hourly).row(720..723, 0).unwrap();
    near(feature(&row, "seen_1d"), 1.0);
    near(feature(&row, "seen_7d"), 2.0 / 7.0);
    near(feature(&row, "seen_28d"), 2.0 / 28.0);
    // Two days ahead, only the older of the two windows was fully delivered.
    near(
        feature(&Rain::new(&hourly).row(720..723, 1).unwrap(), "seen_7d"),
        1.0 / 7.0,
    );
}

#[test]
fn one_wet_report_makes_the_window_wet_and_silence_is_not_dryness() {
    let mut s = dry();
    s.obs[725].rain = 1.0;
    for i in 730..735 {
        s.obs[i].rain = f32::NAN;
    }
    let hourly = Hourly::new(0, &STATIONS[0], &s);
    let rain = Rain::new(&hourly);
    assert_eq!(rain.truth(720..726).rain, 1.0);
    assert_eq!(rain.truth(720..725).rain, 0.0);
    assert_eq!(rain.truth(720..726).thunder, 0.0);
    assert!(rain.truth(728..736).rain.is_nan(), "five of eight hours are unknown");
    assert!(
        rain.truth(725..735).rain.is_nan(),
        "rain must not make a half-reported window count"
    );
    assert_eq!(rain.truth(700..735).rain, 1.0);
}

#[test]
fn a_day_agrees_with_its_parts() {
    let both = |p: f32| Outcome { rain: p, thunder: p };
    let parts = |chances: [f32; 3]| -> Vec<_> {
        let hours = [0..3, 3..6, 6..9];
        hours.into_iter().zip(chances.map(both)).collect()
    };
    let day = |p: f32, window: std::ops::Range<usize>, chances| {
        let c = both(p).agreeing_with(&parts(chances), &window);
        near(c.rain, c.thunder);
        c.rain
    };
    near(day(0.5, 0..9, [0.2, 0.3, 0.1]), 0.5);
    near(day(0.1, 0..9, [0.2, 0.3, 0.1]), 0.3); // not less likely than one of its parts
    near(day(0.9, 0..9, [0.2, 0.3, 0.1]), 0.6); // not more likely than all of them together
    near(day(0.1, 1..6, [0.4, 0.3, 0.9]), 0.3); // the first part is only partly inside,
    near(day(0.9, 1..6, [0.4, 0.3, 0.9]), 0.7); // but it counts for the upper limit
    near(day(0.9, 0..9, [f32::NAN, 0.3, 0.1]), 0.9); // an unknown part limits nothing
}

#[test]
fn daily_history_needs_its_last_report_even_on_a_25_hour_day() {
    for delay in [1u8, 24] {
        let mut s = dry().with_report_delay(delay);
        let (lo, len) = (720usize, 25usize);
        let boundary = lo - 24 - usize::from(delay);
        for i in boundary + 1..s.len() {
            s.obs[i].rain = 1.;
        }
        let h = Hourly::new(0, &STATIONS[0], &s);
        let rain = Rain::new(&h);
        let row = rain.row(lo..lo + len, 0).unwrap();
        near(feature(&row, "seen_1d"), 0.);
        assert!(rain.row(lo..s.len() + 1, 0).is_none());
        assert!(rain.row(lo..lo + len, LEADS).is_none());
    }
}

#[test]
fn missing_cover_is_not_evidence_of_dry_weather() {
    let p = |rain| Outcome { rain, thunder: rain };
    near(p(0.85).agreeing_with(&[], &(1..10)).rain, 0.85);
    let gap = [(2..5, p(0.1)), (6..9, p(0.25))];
    near(p(0.85).agreeing_with(&gap, &(2..9)).rain, 0.85);
    near(p(0.1).agreeing_with(&gap, &(2..9)).rain, 0.25);
    let entire = [(6..9, p(0.25)), (2..6, p(0.1))];
    near(p(0.85).agreeing_with(&entire, &(2..9)).rain, 0.35);
}

#[test]
fn a_part_inherits_the_earliest_issue_of_the_day() {
    let base = dry();
    let mut next = base.clone();
    for v in &mut next.obs[720 - 24..] {
        v.rain = 1.;
    }
    let feature_at = |s: &CitySeries| {
        Rain::new(&Hourly::new(0, &STATIONS[0], s))
            .row_at(742..745, 0, 720)
            .unwrap()
            .map(f32::to_bits)
    };
    assert_eq!(feature_at(&base), feature_at(&next));
}
