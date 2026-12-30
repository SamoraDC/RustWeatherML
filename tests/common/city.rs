//! An artificial city: the same formulas as in the script of the study that wrote `raw.json` and `workshop.json`.
#![allow(dead_code)] // each test file uses only a part of it

use rust_weather_ml::{
    clock::hour_of,
    data::{
        observations::Obs, CitySeries, CAPE, CLOUD, DEW, GFS_CLOUD, GUST, LEADS, N_MODELS, PRESSURE, RADIATION, WIND,
        WIND_DIR,
    },
};
use std::f64::consts::TAU;

pub const HOURS: usize = 100 * 24;

pub fn city() -> CitySeries {
    let start = hour_of("2024-02-01T00:00:00Z".parse().unwrap());
    let mut city = CitySeries::new(start, HOURS);
    for i in 0..HOURS {
        let t = i as f64;
        let day = (TAU * t / 24.0).sin();
        let slow = 3.0 * (TAU * t / 240.0).sin();
        for l in 0..LEADS {
            for m in 0..N_MODELS {
                let missing = (m == 3 && i % 97 == 0) || (m == 6 && i < 500);
                let steps = ((i * 7 + m * 13 + l * 5) % 11) as f64;
                let value = 20.0 + 6.0 * day + slow + 0.25 * steps - 1.2 + 0.1 * (m * l) as f64;
                city.temp[i][l][m] = if missing { f32::NAN } else { value as f32 };
                city.precip[i][l][m] = if (i * 13 + m * 7 + l) % 17 == 0 { 1.5 } else { 0.0 };
            }
            let foggy = if i % 53 == 0 { 9.0 } else { 0.0 };
            let speed = (3 + (i * 5 + l) % 23) as f64;
            let phys = &mut city.phys[i][l];
            phys[DEW] = (12.0 + 2.0 * (TAU * t / 100.0).sin() + 0.1 * l as f64 + foggy) as f32;
            phys[CLOUD] = ((i * 17 + l * 9) % 101) as f32;
            phys[WIND] = speed as f32;
            phys[WIND_DIR] = ((i * 31 + 10 * l) % 360) as f32;
            phys[GUST] = (1.7 * speed) as f32;
            phys[PRESSURE] = (1013.0 + 6.0 * (TAU * t / 150.0).sin() + l as f64) as f32;
            phys[RADIATION] = (800.0 * (TAU * (t - 6.0) / 24.0).sin()).max(0.0) as f32;
            phys[CAPE] = ((i * 3) % 900) as f32;
            phys[GFS_CLOUD] = ((i * 23) % 101) as f32;
        }
        let silent = i % 29 == 0 || (3..=5).contains(&(i % 24));
        let warm = 20.7 + 6.5 * (TAU * (t - 1.0) / 24.0).sin() + slow + 0.3 * ((i * 11) % 7) as f64 - 1.0;
        city.obs[i] = Obs {
            temp: if silent { f32::NAN } else { warm as f32 },
            ..Obs::MISSING
        };
    }
    city
}

/// Fills one forecast cell with nonsense.
pub fn spoil(city: &mut CitySeries, hour: usize, lead: usize) {
    city.temp[hour][lead] = [99.0; N_MODELS];
    city.phys[hour][lead].fill(99.0);
    city.precip[hour][lead].fill(99.0);
}
