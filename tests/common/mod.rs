//! A complete published forecast with plausible numbers, shared by presentation tests.
#![allow(dead_code)] // each test file uses only a part of it

use rust_weather_ml::{
    clock::{hour_of, to_local, to_utc},
    evaluation::{Chance, Score},
    production::forecast::{CityForecast, Condition, DayForecast, Forecast, HourlyForecast, Now, HORIZON},
    production::{
        alerts::AlertKind,
        metrics::{Chances, Comparison, Metrics, RainMetrics, Warned, WarningScore, VOTE},
    },
    stations::STATIONS,
};

pub fn sample() -> Forecast {
    let now = hour_of("2026-12-23T20:00:00Z".parse().unwrap());
    let cities = STATIONS.iter().enumerate().map(|(id, s)| {
        let warm = 25.0 - id as f64;
        let temp = |hour: i64| {
            let solar = (hour as f64 + s.lon / 15.0).rem_euclid(24.0);
            ((warm + 5.0 * ((solar - 9.0) * std::f64::consts::TAU / 24.0).sin()) * 10.0).round() / 10.0
        };
        let ahead = |f: &dyn Fn(i64) -> f64| (1..=HORIZON as i64).map(|k| Some(f(now + k))).collect::<Vec<_>>();
        let today = to_local(now, s.tz).date_naive();
        CityForecast {
            city: s.city.into(),
            label: s.label.into(),
            country_code: s.country_code.into(),
            flag: s.flag.into(),
            timezone: s.tz.name().into(),
            station: s.site.into(),
            now: Some(Now {
                local_time: to_local(now, s.tz).format("%Y-%m-%dT%H:%M").to_string(),
                temperature_c: temp(now),
                measured: s.city != "Oslo",
                humidity_pct: Some(60.0),
                condition: Condition::PartlyCloudy,
            }),
            rained_24h: Some(false),
            measured_c: (0..24).map(|k| Some(temp(now - 23 + k))).collect(),
            daily: (0..3)
                .map(|d| DayForecast {
                    date: (today + chrono::Days::new(d)).to_string(),
                    max_c: Some(warm + 5.4),
                    max_low_c: Some(warm + 4.0),
                    max_high_c: Some(warm + 6.8),
                    min_c: Some(warm - 5.3),
                    min_low_c: Some(warm - 6.0),
                    min_high_c: Some(warm - 4.6),
                    rain_probability: Some(0.2 + 0.25 * d as f64),
                    thunder_probability: Some(0.1),
                    rain_mm: Some(1.5),
                    condition: Condition::PartlyCloudy,
                })
                .collect(),
            hourly: HourlyForecast {
                first_hour_utc: to_utc(now + 1).format("%Y-%m-%dT%H:%M:%SZ").to_string(),
                temperature_c: ahead(&temp),
                low_c: ahead(&|h| temp(h) - 1.2),
                high_c: ahead(&|h| temp(h) + 1.2),
                rain_3h: (0..HORIZON / 3)
                    .map(|k| Some(if k % 8 == 5 { 0.7 } else { 0.1 }))
                    .collect(),
                models_mean_c: ahead(&|h| temp(h) - 0.6),
            },
        }
    });
    Forecast {
        schema_version: 3,
        generated_at_utc: "2026-12-23T20:17:00Z".into(),
        trained_through: "2026-12-22".into(),
        problems: Vec::new(),
        cities: cities.collect(),
    }
}

fn error(mae: f64) -> Score {
    Score {
        n: 1000,
        mae,
        rmse: 1.3 * mae,
        bias: 0.0,
        within_2c: 0.9,
    }
}

/// Hold-out results: errors grow by 0.1 °C per day, and Brazil is 0.2 °C harder than the rest.
pub fn metrics() -> Metrics {
    let compare = |name: &str, mae: f64| Comparison {
        name: name.into(),
        scores: [0.0, 0.2].map(|region| std::array::from_fn(|lead| Some(error(mae + region + 0.1 * lead as f64)))),
    };
    let chances = |name: &str, right: f64| Chances {
        name: name.into(),
        scores: [0.0, 0.02].map(|region| {
            [Some(Chance {
                n: 500,
                frequency: 0.4,
                brier: 0.5 * (1.0 - right),
                right: right - region,
            }); 3]
        }),
    };
    Metrics {
        holdout_start: "2026-04-15".into(),
        holdout_end: "2026-12-22".into(),
        hourly: vec![compare("This project", 0.8), compare("Mean of the 7 models", 1.2)],
        max: vec![
            compare("This project", 0.7),
            compare("hourly", 0.9),
            compare("Mean of the 7 models", 1.3),
        ],
        min: vec![
            compare("This project", 0.5),
            compare("hourly", 0.6),
            compare("Mean of the 7 models", 1.0),
        ],
        by_city: (0..STATIONS.len()).map(|c| Some(error(0.5 + 0.1 * c as f64))).collect(),
        coverage: [0.8; 3],
        rain: RainMetrics {
            day: vec![
                chances("This project", 0.85),
                chances(VOTE, 0.78),
                chances("usual", 0.6),
            ],
            three_hours: vec![chances("This project", 0.9)],
            thunder_day: vec![chances("This project", 0.95)],
            reliability: [None; 10],
        },
        warnings: vec![WarningScore {
            kind: AlertKind::Cooling,
            scores: [[Warned {
                events: 40,
                caught: 30,
                issued: 36,
                right: 30,
            }; 2]; 2],
        }],
    }
}
