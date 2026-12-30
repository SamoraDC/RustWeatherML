//! Local research for H51. Each stage writes once. The synthetic fixture
//! exercises the whole pipeline without reading weather data or weights.
#[path = "support/flux_features.rs"]
mod features;
#[path = "support/flux_learn.rs"]
mod learn;
#[path = "support/flux_weather.rs"]
mod weather;
use anyhow::{bail, ensure, Context, Result};
use features::{Reading, Row, ROW_BYTES};
use learn::Bank;
use rust_weather_ml::{clock::date_start, stations::STATIONS, training::outputs};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const OFFSET: usize = 366 * 24;
const FIT: usize = 232 * 24;
const TEST: usize = FIT + 7 * 24;
const HOURS: usize = 365 * 24;
fn first() -> i64 {
    date_start("2025-02-01".parse().unwrap())
}

fn lag(city: usize, extra: usize, simulated: bool) -> usize {
    let standard = if simulated {
        [1, 24][city]
    } else {
        STATIONS[city].report_lag()
    };
    (standard + extra).min(24)
}

struct Directory {
    simulated: bool,
}
impl Directory {
    fn cities(&self) -> usize {
        if self.simulated {
            2
        } else {
            STATIONS.len()
        }
    }
    fn path(&self, name: &str) -> Result<PathBuf> {
        let here = if self.simulated {
            "data/cache/r35/h51-demo"
        } else {
            "data/cache/r48/h51"
        };
        outputs::artifact(Path::new("data/cache"), &Path::new(here).join(name))
    }
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        fs::read(self.path(name)?).with_context(|| format!("read {name}"))
    }
    fn write(&self, name: &str, b: &[u8]) -> Result<()> {
        outputs::write_once(&self.path(name)?, b)
    }
    fn inputs(&self, hours: usize, extra: usize) -> Result<Vec<Row>> {
        let bytes = self.read(&format!("input-{hours}-{extra}.bin"))?;
        ensure!(bytes.len() == self.cities() * hours * 3 * ROW_BYTES);
        let start = first();
        bytes
            .chunks_exact(ROW_BYTES)
            .enumerate()
            .map(|(i, b)| {
                let city = i / (hours * 3);
                let valid = start + ((i / 3) % hours) as i64;
                Row::parse(b, city, valid, i % 3, lag(city, extra, self.simulated))
            })
            .collect()
    }
    fn targets(&self, hours: usize) -> Result<Vec<f64>> {
        let bytes = self.read(&format!("thermometer-{hours}.bin"))?;
        ensure!(bytes.len() == self.cities() * hours * 24);
        let start = first();
        bytes
            .chunks_exact(24)
            .enumerate()
            .map(|(i, b)| {
                let x = |j: usize| f64::from_le_bytes(b[j * 8..j * 8 + 8].try_into().unwrap());
                ensure!(
                    x(0) == (i / hours) as f64 && x(1) == (start + (i % hours) as i64) as f64 && !x(2).is_infinite()
                );
                Ok(x(2))
            })
            .collect()
    }
    fn thermometers(&self, hours: usize) -> Result<()> {
        let grid = if self.simulated {
            None
        } else {
            Some(weather::grid(hours, 0)?)
        };
        let mut data = Vec::new();
        let start = first();
        for city in 0..self.cities() {
            for t in 0..hours {
                let y = if let Some(grid) = &grid {
                    f64::from(grid[city].obs[t + OFFSET].temp)
                } else if (t + city) % 71 == 0 {
                    f64::NAN
                } else {
                    let (a, b, c) = signal(city, t);
                    a + 0.8 * b + 0.45 * c
                };
                ensure!(!y.is_infinite());
                for v in [city as f64, (start + t as i64) as f64, y] {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        self.write(&format!("thermometer-{hours}.bin"), &data)
    }
    fn build(&self, hours: usize, extra: usize) -> Result<()> {
        let mut data = Vec::with_capacity(self.cities() * hours * 3 * ROW_BYTES);
        if self.simulated {
            fixture(hours, extra, &mut data)?;
        } else {
            weather::calculate(&weather::grid(hours, extra)?, hours, &mut data)?;
        }
        ensure!(data.len() == self.cities() * hours * 3 * ROW_BYTES);
        if hours == HOURS && extra == 0 {
            let saved = self.read(&format!("input-{FIT}-0.bin"))?;
            ensure!(saved.len() == self.cities() * FIT * 3 * ROW_BYTES);
            for (a, b) in saved
                .chunks_exact(FIT * 3 * ROW_BYTES)
                .zip(data.chunks_exact(hours * 3 * ROW_BYTES))
            {
                ensure!(b.starts_with(a), "early features changed when opening longer history");
            }
        }
        self.write(&format!("input-{hours}-{extra}.bin"), &data)
    }
}

fn signal(city: usize, t: usize) -> (f64, f64, f64) {
    let time = t as f64;
    (
        18. + 12. * city as f64 + 4. * (time * 0.26).sin(),
        (time * 0.133 + city as f64).sin(),
        (time * 4.9).cos(),
    )
}
fn fixture(hours: usize, extra: usize, data: &mut Vec<u8>) -> Result<()> {
    let start = first();
    for city in 0..2 {
        let delay = lag(city, extra, true);
        for t in 0..hours {
            let (a, b, c) = signal(city, t);
            for l in 0..3 {
                let mut members = std::array::from_fn(|k| (a + 0.3 * (k as f64 - 3.0) * b) as f32);
                if t % 7 == 0 {
                    members[6] = f32::NAN;
                }
                if t % 67 == 0 {
                    members[2] = f32::NAN;
                }
                Reading {
                    network: (a + (l as f64) * 0.45 * c + 0.01 * delay as f64) as f32,
                    rms: (0.65 + 0.3 * l as f64) as f32,
                    shift: (0.035 * c) as f32,
                    stretch: (1. + 0.2 * c) as f32,
                    teacher: (a + b) as f32,
                    members,
                    weather: [
                        (a - 5.) as f32,
                        (50. + 50. * b) as f32,
                        if t % 17 == 0 { f32::NAN } else { 10. },
                        (400. + 400. * c) as f32,
                    ],
                }
                .make(city, start + t as i64, l, delay)?
                .append(data);
            }
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 2 && matches!(args[0].as_str(), "simulated" | "separated"),
        "flux simulated|separated prepare|fit|replay|predict|verify"
    );
    let start = Instant::now();
    let dir = Directory {
        simulated: args[0] == "simulated",
    };
    ensure!(
        first() + FIT as i64 == date_start("2025-09-21".parse()?)
            && first() + TEST as i64 == date_start("2025-09-28".parse()?)
            && first() + HOURS as i64 == date_start("2026-02-01".parse()?)
    );
    match args[1].as_str() {
        "prepare" => {
            dir.build(FIT, 0)?;
            dir.thermometers(FIT)?;
        }
        "fit" => learn::fit(&dir)?,
        "replay" => {
            Bank::read(&dir)?;
            for extra in 0..=1 {
                dir.build(HOURS, extra)?;
            }
        }
        "predict" => {
            let bank = Bank::read(&dir)?;
            for extra in 0..=1 {
                let bytes = bank.predict(&dir.inputs(HOURS, extra)?)?;
                dir.write(&format!("forecast{extra}.bin"), &bytes)?;
            }
        }
        "verify" => {
            let bank = Bank::read(&dir)?;
            ensure!((0..=1).all(|extra| dir.path(&format!("forecast{extra}.bin")).is_ok_and(|p| p.is_file())));
            dir.thermometers(HOURS)?;
            for extra in 0..=1 {
                bank.score(&dir, extra)?;
            }
        }
        _ => bail!("unknown action"),
    }
    println!("{} {} in {:.2}s", args[0], args[1], start.elapsed().as_secs_f64());
    Ok(())
}
