//! 51g. Label-free sensitivity to a revision of the inputs. No forecast is replaced.
#[path = "support/flux_features.rs"]
mod features;
use anyhow::{ensure, Result};
use features::{Row, NAMES, ROW_BYTES};
use probability_flux::{Clock, Extrema, Input, Model, Schema, Stamp};
use rust_weather_ml::{clock::date_start, stations::STATIONS, training::outputs};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

const H: usize = 365 * 24;
const START: usize = 239 * 24;
const RECORD: usize = 6 * 27 * 8;

fn append(output: &mut Vec<u8>, all: Extrema, fixed: Extrema, a: f64, b: f64, tol: f64) -> Result<()> {
    let v = [a, b, all.low.value, all.high.value, fixed.low.value, fixed.high.value];
    ensure!(v.iter().all(|x| x.is_finite()));
    ensure!(v[2] <= v[0].min(v[1]).min(v[4]) + tol && v[3] + tol >= v[0].max(v[1]).max(v[5]));
    ensure!(v[4] <= v[0] + tol && v[5] + tol >= v[0]);
    for x in v {
        output.extend(x.to_le_bytes());
    }
    Ok(())
}

fn main() -> Result<()> {
    let arg: Vec<_> = std::env::args().skip(1).collect();
    ensure!(arg.len() == 1 && matches!(arg[0].as_str(), "simulated" | "separated"));
    let sim = arg[0] == "simulated";
    let cities = if sim { 2 } else { STATIONS.len() };
    let root = Path::new(if sim {
        "data/cache/r35/h51-demo"
    } else {
        "data/cache/r48/h51"
    });
    let path = |name: &str| outputs::artifact(Path::new("data/cache"), &root.join(name));
    let open = |name: &str, size: usize| -> Result<_> {
        let f = File::open(path(name)?)?;
        ensure!(f.metadata()?.len() == size as u64);
        Ok(BufReader::new(f))
    };
    let mut stream = [
        open("input-8760-0.bin", cities * H * 3 * ROW_BYTES)?,
        open("input-8760-1.bin", cities * H * 3 * ROW_BYTES)?,
    ];
    let n = cities * (H - START) * 3;
    let mut previous = [open("forecast0.bin", n * RECORD)?, open("forecast1.bin", n * RECORD)?];
    let start = date_start("2025-02-01".parse()?);
    let data = std::fs::read(path("full.flux")?)?;
    let model = Model::from_bytes(&data)?;
    ensure!(model.clock() == Clock::Nominal && model.to_bytes() == data);
    ensure!(model.trained_before() == start + 233 * 24 && model.schema() == &Schema::new(&NAMES)?);
    let mut output = Vec::with_capacity(n * 33 * 8);
    let mut tmp = Vec::with_capacity(ROW_BYTES);
    for city in 0..cities {
        let delay = if sim {
            [1, 24][city]
        } else {
            STATIONS[city].report_lag()
        };
        for f in &mut stream {
            f.seek(SeekFrom::Current((START * 3 * ROW_BYTES) as i64))?;
        }
        for hour in START..H {
            let valid = start + hour as i64;
            for i in 0..3 {
                let mut cases = [Row([0.; features::COLUMNS]); 2];
                for j in 0..2 {
                    let mut b = [0; ROW_BYTES];
                    stream[j].read_exact(&mut b)?;
                    cases[j] = Row::parse(&b, city, valid, i, (delay + j).min(24))?;
                    tmp.clear();
                    cases[j].append(&mut tmp);
                    ensure!(tmp == b);
                }
                let issued = valid - (i as i64 + 1) * 24;
                let stamp = Stamp {
                    series: city as u32,
                    issued,
                    valid,
                    received: issued,
                    clock: Clock::Nominal,
                };
                let one = Input::new(model.schema(), stamp, cases[0].pilot()?, cases[0].x())?;
                let two = Input::new(model.schema(), stamp, cases[1].pilot()?, cases[1].x())?;
                if delay == 24 {
                    ensure!(
                        one.features() == two.features()
                            && one.pilot().center() == two.pilot().center()
                            && one.pilot().sd() == two.pilot().sd()
                    );
                }
                let a = model.forecast(one)?;
                let b = model.forecast(two)?;
                for (old, f) in previous.iter_mut().zip([&a, &b]) {
                    let mut bytes = [0_u8; RECORD];
                    old.read_exact(&mut bytes)?;
                    let median = f.median();
                    let summary = [
                        median,
                        f.mean(),
                        f.quantile(0.025)?,
                        f.quantile(0.1)?,
                        f.quantile(0.9)?,
                        f.quantile(0.975)?,
                        f.probability(median - 1., median + 1.)?,
                    ];
                    for (chunk, x) in bytes[27 * 8..54 * 8]
                        .chunks_exact(8)
                        .zip(summary.into_iter().chain(f.density_ratios()))
                    {
                        ensure!(chunk == x.to_le_bytes(), "changed prediction");
                    }
                }
                for x in [city as f64, valid as f64, (i + 1) as f64] {
                    output.extend(x.to_le_bytes());
                }
                let region = model.region(one, two)?;
                let fixed = model.region(one, Input::new(model.schema(), stamp, one.pilot(), two.features())?)?;
                for p in [0.1, 0.5, 0.9] {
                    append(
                        &mut output,
                        region.quantile(p)?,
                        fixed.quantile(p)?,
                        a.quantile(p)?,
                        b.quantile(p)?,
                        1e-8,
                    )?;
                }
                for y in [one.pilot().center() - 1., one.pilot().center() + 1.] {
                    append(&mut output, region.cdf(y)?, fixed.cdf(y)?, a.cdf(y)?, b.cdf(y)?, 1e-9)?;
                }
            }
        }
    }
    ensure!(output.len() == n * 33 * 8);
    outputs::write_once(&path("envelope.bin")?, &output)?;
    println!(
        "{n} pairs, {} original scalar forecasts unchanged, {} extrema",
        n * 2 * 27,
        n * 20
    );
    Ok(())
}
