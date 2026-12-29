//! Read only the isolated, shape-checked hourly restoration of the legacy regional study.
use anyhow::{ensure, Result};
use rust_weather_ml::models::master::Scales;
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub const STATIONS: usize = 541;
pub const FIRST: usize = 366 * 24;
pub const HOURS: usize = 365 * 24;
pub const T: usize = FIRST + HOURS;
pub const FEATURES: usize = 59;
pub const SIZE: usize = FEATURES + 2;
pub const DIR: &str = "data/cache/r35/regions";

#[derive(Deserialize)]
pub struct Split {
    pub train: Vec<usize>,
    pub test: Vec<usize>,
    pub km: f64,
}
#[derive(Deserialize)]
pub struct Meta {
    pub stations: Vec<usize>,
    pub cells: Vec<usize>,
    pub inputs: Vec<String>,
    pub scales: Scales,
    time_steps: usize,
    cut: usize,
    pub splits: Vec<Split>,
}
pub fn metadata() -> Result<Meta> {
    let path = Path::new(DIR);
    let m: Meta = serde_json::from_slice(&fs::read(path.join("hours.json"))?)?;
    ensure!(m.stations.len() == STATIONS && m.stations.windows(2).all(|p| p[0] < p[1]) && m.cells.len() == STATIONS);
    ensure!(m.time_steps == T && m.cut == FIRST - 7 * 24 && m.inputs.len() == FEATURES);
    ensure!(m.scales.mean.len() == FEATURES && m.scales.scale.len() == FEATURES && m.scales.unit > 0.);
    ensure!(
        m.scales.mean.iter().all(|v| v.is_finite())
            && m.scales
                .scale
                .iter()
                .enumerate()
                .all(|(k, &s)| s.is_finite() && (s > 0. || s == 0. && m.inputs[k] == "d_ecmwf_aifs025_single"))
    );
    ensure!(m.splits.len() == 5);
    let mut seen = [false; STATIONS];
    for split in &m.splits {
        ensure!(split.km >= 150. && split.test.iter().chain(&split.train).all(|&i| i < STATIONS));
        ensure!([&split.test, &split.train]
            .iter()
            .all(|a| !a.is_empty() && a.windows(2).all(|p| p[0] < p[1])));
        for &i in &split.test {
            ensure!(!seen[i] && split.train.iter().all(|&j| m.cells[i] != m.cells[j]));
            seen[i] = true;
        }
    }
    ensure!(seen.iter().all(|b| *b));
    ensure!(fs::metadata(path.join("hours.f32"))?.len() == (STATIONS * T * 4 * SIZE) as u64);
    Ok(m)
}

pub fn floats(file: &mut File, first: usize, n: usize) -> Result<Vec<f32>> {
    file.seek(SeekFrom::Start((first * 4) as u64))?;
    let mut bytes = vec![0u8; n * 4];
    file.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
