//! The fitting pipeline: archive layout, time splits and the teacher/student hierarchy.
#![cfg(feature = "train")]

use chrono::NaiveDate;
use rust_weather_ml::{
    clock::parse_hour,
    data::{CitySeries, LEADS, N_MODELS},
    features::{hourly::Hourly, rain::Rain},
    production::alerts::AlertKind,
    stations::STATIONS,
    training::{
        evaluate::{issue_alerts, warnings, Seen},
        history::{chunks, Quota},
        hourly::{fit_hourly, folds, Table},
        rain::fit_chances,
    },
};
use std::time::{Duration, Instant};

fn day(s: &str) -> NaiveDate {
    s.parse().unwrap()
}

#[test]
fn archive_chunks_cover_the_period_once_and_keep_stable_starts() {
    let c = chunks(day("2024-02-01"), day("2024-12-31"));
    assert_eq!(c.first().unwrap().0, day("2024-02-01"));
    assert_eq!(c.last().unwrap().1, day("2024-12-31"));
    assert!(c.windows(2).all(|w| w[0].1.succ_opt().unwrap() == w[1].0));
    let later = chunks(day("2024-02-01"), day("2025-06-30"));
    assert_eq!(
        c[0], later[0],
        "finished chunks keep their file name when the archive grows"
    );
}

#[test]
fn quota_blocks_only_when_a_limit_would_be_exceeded() {
    let t = Instant::now();
    let mut q = Quota::new(100.0, 250.0);
    assert_eq!(q.delay(60.0, t), Duration::ZERO);
    q.spend(60.0, t);
    assert_eq!(q.delay(40.0, t), Duration::ZERO);
    assert_eq!(
        q.delay(41.0, t + Duration::from_secs(10)),
        Duration::from_secs(50),
        "waits for the minute to roll"
    );
    q.spend(100.0, t + Duration::from_secs(61));
    q.spend(90.0, t + Duration::from_secs(122));
    assert_eq!(
        q.delay(1.0, t + Duration::from_secs(200)),
        Duration::from_secs(3400),
        "waits for the hour to roll"
    );
}

/// Station error = +2 °C at 15 UTC everywhere, plus an extra +3 °C that only city 1 has at 3 UTC.
fn synthetic() -> Vec<CitySeries> {
    (0..2)
        .map(|city| {
            let mut s = CitySeries::new(parse_hour("2025-01-01T00:00").unwrap(), 200 * 24);
            for i in 0..s.len() {
                let base = 15.0 + ((i * 31) % 97) as f32 * 0.1;
                s.temp[i] = [[base; N_MODELS]; LEADS];
                let extra = if city == 1 && i % 24 == 3 && (i / 24) % 2 == 0 {
                    3.0
                } else {
                    0.0
                };
                s.obs[i].temp = base + if i % 24 == 15 { 2.0 } else { 0.0 } + extra;
            }
            s
        })
        .collect()
}

#[test]
fn folds_partition_time_and_fit_strictly_before_each_block() {
    let table = Table::build(&synthetic());
    let f = folds(&table, 4, i64::MAX);
    assert!(f[0].fit.is_empty());
    assert!(f[1..].iter().all(|part| !part.fit.is_empty()));
    let mut seen = vec![0; table.len()];
    for fold in &f {
        fold.predict.iter().for_each(|&r| seen[r as usize] += 1);
        let hours: Vec<i64> = fold.predict.iter().map(|&r| table.keys[r as usize].hour).collect();
        let lo = *hours.iter().min().unwrap();
        assert!(fold.fit.iter().all(|&r| {
            let h = table.keys[r as usize].hour;
            h < lo - 7 * 24
        }));
    }
    assert!(
        seen.iter().all(|&n| n == 1),
        "every row is predicted by exactly one fold"
    );
}

#[test]
fn the_hierarchy_learns_the_shared_error_and_lets_a_student_help_only_where_it_does() {
    let table = Table::build(&synthetic());
    let rows: Vec<u32> = (0..table.len() as u32).collect();
    let model = fit_hourly(&table, &rows, &[false, true]);
    assert!(model.students[0].is_none() && model.students[1].is_some());
    let at = |city: usize, utc: i64| {
        let i = table
            .keys
            .iter()
            .rposition(|k| k.city == city && k.hour % 24 == utc && k.lead == 0)
            .unwrap();
        model.correction(city, &table.x.row(i))
    };
    assert!((at(0, 15) - 2.0).abs() < 0.3 && (at(1, 15) - 2.0).abs() < 0.3);
    assert!(at(0, 9).abs() < 0.3);
}

#[test]
fn chances_are_as_high_as_the_forecasts_deserve() {
    // Every third day all models announce rain from 18 to 21 UTC. It comes three times out of four.
    let announced = |day: usize| day.is_multiple_of(3);
    let mut cities = synthetic();
    for (city, s) in cities.iter_mut().enumerate() {
        for i in 0..s.len() {
            let (day, hour) = (i / 24, i % 24);
            let wet = announced(day) && (18..21).contains(&hour);
            s.precip[i] = [[if wet { 2.0 } else { 0.0 }; N_MODELS]; LEADS];
            let comes = (day / 3 + city) % 4 != 0;
            s.obs[i].rain = f32::from(u8::from(wet && comes));
            s.obs[i].thunder = 0.0;
        }
    }
    let model = fit_chances(&cities, i64::MAX).unwrap();
    let hourly = Hourly::new(0, &STATIONS[0], &cities[0]);
    let rain = Rain::new(&hourly);
    let average = |hours: std::ops::Range<usize>, wanted: bool| {
        let days: Vec<usize> = (40..190).filter(|&d| announced(d) == wanted).collect();
        let sum: f32 = days
            .iter()
            .map(|d| {
                model
                    .of(&rain, d * 24 + hours.start..d * 24 + hours.end, 0)
                    .unwrap()
                    .rain
            })
            .sum();
        sum / days.len() as f32
    };
    let (rainy, dry) = (average(3..27, true), average(3..27, false));
    assert!(
        (rainy - 0.75).abs() < 0.08 && dry < 0.05,
        "whole days: {rainy} and {dry}"
    );
    let (rainy, morning) = (average(18..21, true), average(9..12, true));
    assert!(
        (rainy - 0.75).abs() < 0.08 && morning < 0.05,
        "three hours: {rainy} and {morning}"
    );
    assert!(model.of(&rain, 3000..3024, 0).unwrap().thunder < 0.02);
}

#[test]
fn rain_now_makes_rain_in_the_next_hours_more_likely_for_a_while() {
    // Showers of nine hours that no weather model sees coming.
    let mut cities = synthetic();
    for (city, s) in cities.iter_mut().enumerate() {
        for i in 0..s.len() {
            let spell = (i + 31 * city) / 9;
            s.precip[i] = [[0.0; N_MODELS]; LEADS];
            s.obs[i].rain = f32::from(u8::from((spell * 7919) % 11 < 2));
            s.obs[i].thunder = 0.0;
        }
    }
    let model = fit_chances(&cities, i64::MAX).unwrap();
    let echo = &model.echo;
    let rain: Vec<_> = echo.iter().map(|e| e.rain).collect();
    // At the instant immediately before the window, METAR's nominal
    // receipt delay excludes that instant's own report. No effect can be
    // estimated there. The first available report is one hour older.
    let first = STATIONS[0].report_lag();
    assert_eq!(first, 1);
    assert_eq!(rain[0], [0., 0.]);
    let hourly = Hourly::new(0, &STATIONS[0], &cities[0]);
    let features = Rain::new(&hourly);
    let plain = model.of(&features, 3000..3003, 0).unwrap().rain;
    let recent = model.after(2999, &features, 3000..3003, 0).unwrap().rain;
    assert_eq!(recent, plain);
    let admissible = model.after(2998, &features, 3000..3003, 0).unwrap().rain;
    assert_ne!(admissible, plain);
    assert!(rain[first][1] > 2.0 && rain[first][0] < -0.3, "{rain:?}");
    assert!(rain[5][1] < rain[first][1] - 0.5, "it fades: {rain:?}");
    assert!(
        echo.iter().all(|e| e.thunder[1].abs() < 0.1),
        "never seen, never assumed"
    );
}

#[test]
fn warnings_are_judged_by_what_happened_on_the_day_they_announced() {
    let day = |max: f32, thunder: f32| Seen {
        max,
        rain: 0.0,
        thunder,
    };
    // Real maxima: 30, 30, 23 (front), 24, 30 (heat), 30; one storm on day 1.
    let truth = [
        day(30.0, 0.0),
        day(30.0, 1.0),
        day(23.0, 0.0),
        day(24.0, 0.0),
        day(30.0, 0.0),
        day(30.0, 0.0),
    ];
    // The front is announced one and two days ahead, the storm never, and a false front for day 5.
    let initial = [30., 30., 24., 24., 30., 25.];
    let forecast = |d: usize, lead: usize| day(if (d, lead) == (5, 1) { 30. } else { initial[d] }, 0.1);
    let issued: Vec<_> = (0..initial.len())
        .map(|d| {
            let future: Vec<_> = (d + 1..initial.len())
                .take(2)
                .enumerate()
                .map(|(k, i)| forecast(i, k))
                .collect();
            issue_alerts(forecast(d, 0), &future, Some(false)).unwrap()
        })
        .collect();
    let result = warnings(&truth, &issued).unwrap();
    assert!(warnings(&truth, &issued[1..]).is_err());
    let mut dropped = issued.clone();
    dropped[0] = issue_alerts(day(30., 0.), &[], Some(false)).unwrap();
    assert!(warnings(&truth, &dropped).is_err());
    let of = |kind: AlertKind, ahead: usize| {
        let w = result.iter().find(|w| w.0 == kind).unwrap().1[ahead - 1];
        (w.events, w.caught, w.issued, w.right)
    };
    assert_eq!(of(AlertKind::Cooling, 1), (1, 1, 2, 1));
    assert_eq!(of(AlertKind::Cooling, 2), (1, 1, 1, 1));
    assert_eq!(of(AlertKind::Warming, 1), (1, 1, 1, 1));
    assert_eq!(of(AlertKind::Storm, 1), (1, 0, 0, 0));
}

#[test]
fn offline_cache_does_not_silently_turn_an_absent_chunk_into_a_missing_season() {
    let d = tempfile::tempdir().unwrap();
    let r = rust_weather_ml::training::history::load(d.path(), day("2025-12-04"), day("2026-01-31"), true);
    assert!(r.is_err());
}
