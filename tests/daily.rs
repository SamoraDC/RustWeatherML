//! Calendar days: local boundaries, observed extremes and leak-free daily features.

use chrono::NaiveDate;
use rust_weather_ml::{
    clock::parse_hour,
    data::{CitySeries, LEADS, N_MODELS},
    features::{
        daily::{names, Daily, Extreme},
        hourly::Hourly,
    },
    models::workshop::Estimate,
    stations::STATIONS,
};

const DAYS: usize = 50;

/// A clean diurnal cycle peaking at 18:00 UTC (15:00 in São Paulo): 15–25 °C, station 1 °C warmer.
fn series() -> CitySeries {
    let mut s = CitySeries::new(parse_hour("2026-03-01T00:00").unwrap(), DAYS * 24);
    for i in 0..s.len() {
        let t = 20.0 + 5.0 * ((i as f32 - 12.0) * std::f32::consts::TAU / 24.0).sin();
        s.temp[i] = [[t; N_MODELS]; LEADS];
        s.obs[i].temp = t + 1.0;
    }
    s
}

fn guess(s: &CitySeries) -> Vec<[Estimate; LEADS]> {
    let of = |models: [f32; N_MODELS]| Estimate {
        value: models[0],
        spread: 1.0,
    };
    s.temp.iter().map(|t| t.map(of)).collect()
}

fn feature(row: &[f32], name: &str) -> f32 {
    row[names()
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("no feature {name}"))]
}

#[test]
fn days_follow_the_local_calendar() {
    let s = series();
    let h = Hourly::new(0, &STATIONS[0], &s);
    let g = guess(&s);
    let d = Daily::new(&h, &g);
    let first_full = d.days().iter().find(|x| x.hours.len() == 24).unwrap();
    assert_eq!(first_full.date, NaiveDate::from_ymd_opt(2026, 3, 1).unwrap());
    assert_eq!(first_full.hours.start, 3, "midnight in São Paulo is 03:00 UTC");
}

#[test]
fn observed_extremes_need_most_of_the_day() {
    let mut s = series();
    for i in 30 * 24..30 * 24 + 12 {
        s.obs[i].temp = f32::NAN;
    }
    let h = Hourly::new(0, &STATIONS[0], &s);
    let g = guess(&s);
    let d = Daily::new(&h, &g);
    let truth = |i: usize| d.truth(i);
    assert!((truth(10).max - 26.0).abs() < 1e-3 && (truth(10).min - 16.0).abs() < 1e-3);
    let broken = d.days().iter().position(|x| x.hours.contains(&(30 * 24 + 5))).unwrap();
    assert!(truth(broken).max.is_nan(), "half a day of data is not a daily maximum");
}

#[test]
fn a_station_that_closes_at_night_still_has_daily_extremes() {
    let mut s = series();
    for i in 0..s.len() {
        // São José dos Campos reports from 06:00 to 23:00 local time.
        if (3..9).contains(&(i % 24)) {
            s.obs[i].temp = f32::NAN;
        }
    }
    let h = Hourly::new(2, &STATIONS[2], &s);
    let g = guess(&s);
    let d = Daily::new(&h, &g);
    assert!((d.truth(10).max - 26.0).abs() < 1e-3);
    assert!((d.truth(10).min - 17.464).abs() < 1e-3, "lowest reading while open");
}

#[test]
fn features_describe_the_day_and_the_recent_error() {
    let s = series();
    let h = Hourly::new(0, &STATIONS[0], &s);
    let g = guess(&s);
    let d = Daily::new(&h, &g);
    let row = d.row(40, 0, Extreme::Max).unwrap();
    assert!((row.base - 25.0).abs() < 1e-3);
    assert!((feature(&row.x, "bias_28d") - 1.0).abs() < 1e-3);
    assert!(
        (feature(&row.x, "last_observed") - 1.0).abs() < 1e-3,
        "yesterday's maximum relative to the guess"
    );
    assert!((feature(&row.x, "amplitude") - 10.0).abs() < 1e-3);
    assert_eq!(names().len(), row.x.len());
}

#[test]
fn daily_rows_never_use_days_that_were_not_over_when_the_forecast_was_issued() {
    let honest = series();
    let day = 40;
    for lead in 0..LEADS {
        let g = guess(&honest);
        let h = Hourly::new(0, &STATIONS[0], &honest);
        let d = Daily::new(&h, &g);
        let first_unknown = d.days()[day - lead].hours.start;
        let mut tampered = honest.clone();
        for i in first_unknown..tampered.len() {
            tampered.obs[i].temp = 60.0;
        }
        let t = Hourly::new(0, &STATIONS[0], &tampered);
        let e = Daily::new(&t, &g);
        for side in [Extreme::Max, Extreme::Min] {
            let bits = |d: &Daily| d.row(day, lead, side).unwrap().x.map(f32::to_bits);
            assert_eq!(bits(&d), bits(&e), "lead {}", lead + 1);
        }
    }
}

#[test]
fn earliest_issue_cannot_know_an_unfinished_day_even_across_dst() {
    use rust_weather_ml::stations::Source;
    let honest = series();
    let guesses = guess(&honest);
    for city in [0, 4, 8] {
        let station = &STATIONS[city];
        let lag = if matches!(station.source, Source::Meteostat(_)) {
            24
        } else {
            1
        };
        let features = Hourly::new(city, station, &honest);
        let d = Daily::new(&features, &guesses);
        for day in [9, 10, 40] {
            for lead in 0..LEADS {
                let issue = d.days()[day].hours.start - 24 * (lead + 1);
                let mut bad = honest.clone();
                for o in &mut bad.obs[issue + 1 - lag..] {
                    o.temp = 62.;
                }
                let corrupt = Hourly::new(city, station, &bad);
                let other = Daily::new(&corrupt, &guesses);
                for side in [Extreme::Min, Extreme::Max] {
                    let values = |table: &Daily| table.row(day, lead, side).unwrap().x.map(f32::to_bits);
                    assert_eq!(values(&d), values(&other), "city {city}, day {day}, lead {}", lead + 1);
                }
            }
        }
    }
}

#[test]
fn a_complete_local_day_allows_23_and_25_hours_but_no_fragments() {
    use rust_weather_ml::features::daily::local_days;
    for (stamp, n) in [("2025-03-08T12:00", 23), ("2025-11-01T12:00", 25)] {
        let s = CitySeries::new(parse_hour(stamp).unwrap(), 72);
        let tz = STATIONS[4].tz;
        let days = local_days(&s, tz);
        assert!(!days.first().unwrap().complete(&s, tz));
        assert!(!days.last().unwrap().complete(&s, tz));
        assert!(days.iter().any(|d| d.hours.len() == n && d.complete(&s, tz)));
    }
}
