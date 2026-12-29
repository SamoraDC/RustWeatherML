//! Arithmetic contributions of the 26 inputs of the frozen 51 law.
//! The forecast stage reads no outcomes. The score stage cannot take place
//! before the separate verdict. No fitted parameter or prediction is saved.
#[path = "support/flux_features.rs"]
mod features;
use anyhow::{ensure, Result};
use features::{Row, NAMES, ROW_BYTES};
use probability_flux::{Clock, Input, Model, Outcome, Schema, Stamp};
use rust_weather_ml::{clock::date_start, stations::STATIONS, training::outputs};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

const FIT: usize = 232 * 24;
const START: usize = FIT + 7 * 24;
const H: usize = 365 * 24;
const RECORD: usize = 6 * 27 * 8;
const WIDTH: usize = 6 + 26;

fn row(src: &mut impl Read, city: usize, valid: i64, lead: usize, delay: usize) -> Result<Row> {
    let mut b = [0; ROW_BYTES];
    src.read_exact(&mut b)?;
    let parsed = Row::parse(&b, city, valid, lead, delay)?;
    let mut roundtrip = Vec::with_capacity(ROW_BYTES);
    parsed.append(&mut roundtrip);
    ensure!(roundtrip == b, "feature roundtrip changed");
    Ok(parsed)
}
fn stamp(city: usize, valid: i64, lead: usize) -> Stamp {
    let issued = valid - 24 * (lead as i64 + 1);
    Stamp {
        series: city as u32,
        valid,
        issued,
        received: issued,
        clock: Clock::Nominal,
    }
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 2
            && matches!(args[0].as_str(), "simulated" | "separated")
            && matches!(args[1].as_str(), "forecast" | "score")
    );
    let sim = args[0] == "simulated";
    let (cities, root) = if sim {
        (2, "data/cache/r35/h51-demo")
    } else {
        (STATIONS.len(), "data/cache/r48/h51")
    };
    let lag = |c: usize| if sim { [1, 24][c] } else { STATIONS[c].report_lag() };
    let path = |name: &str| outputs::artifact(Path::new("data/cache"), &Path::new(root).join(name));
    let open = |name: &str, size: usize| -> Result<_> {
        let f = File::open(path(name)?)?;
        ensure!(f.metadata()?.len() == size as u64, "invalid length {name}");
        Ok(BufReader::new(f))
    };
    let start = date_start("2025-02-01".parse()?);
    let schema = Schema::new(&NAMES)?;
    let task = &args[1];
    let score = task == "score";
    let model = Model::from_bytes(&std::fs::read(path("full.flux")?)?)?;
    ensure!(model.schema() == &schema && model.trained_before() == start + 233 * 24);
    let n = cities * (H - START) * 3;
    let number = |b: &[u8], k: usize| f64::from_le_bytes(b[k * 8..k * 8 + 8].try_into().unwrap());
    if score {
        ensure!(
            path(if sim { "software-test.json" } else { "verdict.json" })?.is_file()
                && path("parts-forecast.json")?.is_file(),
            "first close forecast accounting and the verdict"
        );
    }
    for extra in 0..2 {
        let mut inputs = open(&format!("input-8760-{extra}.bin"), cities * H * 3 * ROW_BYTES)?;
        let mut forecasts = open(&format!("forecast{extra}.bin"), n * RECORD)?;
        let mut truth = if score {
            Some(open("thermometer-8760.bin", cities * H * 24)?)
        } else {
            None
        };
        let mut losses = if score {
            Some(open(&format!("scores{extra}.bin"), n * 12 * 8)?)
        } else {
            None
        };
        let mut out = Vec::with_capacity(n * WIDTH * 8);
        let mut add = |v: f64| out.extend(v.to_le_bytes());
        let mut missing = 0;
        for city in 0..cities {
            let delay = (lag(city) + extra).min(24);
            let t0 = city * H + START;
            inputs.seek(SeekFrom::Start((t0 * 3 * ROW_BYTES) as u64))?;
            if let Some(file) = truth.as_mut() {
                file.seek(SeekFrom::Start((t0 * 24) as u64))?;
            }
            for t in START..H {
                let valid = start + t as i64;
                let y = if let Some(file) = truth.as_mut() {
                    let mut raw = [0; 24];
                    file.read_exact(&mut raw)?;
                    ensure!(
                        number(&raw, 0) == city as f64
                            && number(&raw, 1) == valid as f64
                            && !number(&raw, 2).is_infinite()
                    );
                    number(&raw, 2)
                } else {
                    f64::NAN
                };
                for lead in 0..3 {
                    let r = row(&mut inputs, city, valid, lead, delay)?;
                    let input = Input::new(&schema, stamp(city, valid, lead), r.pilot()?, r.x())?;
                    let mut frozen = [0; RECORD];
                    forecasts.read_exact(&mut frozen)?;
                    let point = model.quantile_parts(input, 0.5)?;
                    ensure!(
                        frozen[27 * 8..28 * 8] == point.adjusted.to_le_bytes(),
                        "changed forecast"
                    );
                    add(city as f64);
                    add(valid as f64);
                    add((lead + 1) as f64);
                    let info = if let Some(scores) = losses.as_mut() {
                        let mut raw = [0; 96];
                        scores.read_exact(&mut raw)?;
                        if !y.is_finite() {
                            ensure!((0..12).all(|k| number(&raw, k).is_nan()));
                            missing += 1;
                            for _ in 3..WIDTH {
                                add(f64::NAN);
                            }
                            continue;
                        }
                        let truth = Outcome {
                            series: city as u32,
                            valid,
                            value: y,
                            received: valid + delay as i64,
                        };
                        let info = model.crps_parts(input, truth, start + H as i64 + 24)?;
                        ensure!(
                            raw[24..32] == info.adjusted.to_le_bytes() && (number(&raw, 1) - info.pilot).abs() < 1e-8,
                            "changed loss"
                        );
                        info
                    } else {
                        point
                    };
                    ensure!(info.residual.abs() < 1e-8 && info.terms.len() == NAMES.len());
                    add(info.pilot);
                    add(info.adjusted);
                    add(info.residual);
                    for v in info.terms {
                        add(v);
                    }
                }
            }
        }
        ensure!(out.len() == n * WIDTH * 8);
        outputs::write_once(&path(&format!("parts-{task}{extra}.bin"))?, &out)?;
        println!("lag {extra}, {task}, {n} rows, {missing} missing");
    }
    Ok(())
}
