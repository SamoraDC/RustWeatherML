//! 51n. Reproduce the frozen full fit, and check the effect of incomplete
//! optimization without touching the labels of the evaluation calendar.
#[path = "support/flux_features.rs"]
mod features;
use anyhow::{ensure, Result};
use features::{Row, NAMES, ROW_BYTES};
use probability_flux::{Clock, Input, Outcome, Schema, Stamp, Trainer};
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
const WIDTH: usize = 3 + 19 + 3 * 3 + 3;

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
    ensure!(args.len() == 1 && matches!(args[0].as_str(), "simulated" | "separated"));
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
    let mut data = open("input-5568-0.bin", cities * FIT * 3 * ROW_BYTES)?;
    let mut truth = open("thermometer-5568.bin", cities * FIT * 24)?;
    let mut trainer = Trainer::new(schema.clone(), start + 233 * 24, Clock::Nominal);
    for city in 0..cities {
        let mut y = Vec::with_capacity(FIT);
        for t in 0..FIT {
            let mut b = [0; 24];
            truth.read_exact(&mut b)?;
            let x = |k: usize| f64::from_le_bytes(b[8 * k..8 * k + 8].try_into().unwrap());
            ensure!(x(0) == city as f64 && x(1) == (start + t as i64) as f64 && !x(2).is_infinite());
            y.push(x(2));
        }
        let count = y.iter().filter(|x| x.is_finite()).count();
        ensure!(count > 0);
        for (t, value) in y.into_iter().enumerate() {
            let valid = start + t as i64;
            for lead in 0..3 {
                let r = row(&mut data, city, valid, lead, lag(city))?;
                if value.is_finite() {
                    let x = Input::new(&schema, stamp(city, valid, lead), r.pilot()?, r.x())?;
                    trainer.observe(
                        x,
                        Outcome {
                            series: city as u32,
                            valid,
                            received: valid + lag(city) as i64,
                            value,
                        },
                        1. / count as f64,
                    )?;
                }
            }
        }
    }
    drop(truth);
    let fitted = trainer.fit_with_stability()?;
    ensure!(
        fitted.model().to_bytes() == std::fs::read(path("full.flux")?)?,
        "weights changed"
    );
    let report = fitted.report();
    let fit: serde_json::Value = serde_json::from_slice(&std::fs::read(path("fit.json")?)?)?;
    ensure!(fit["full"]["observations"].as_u64() == Some(report.observations));
    ensure!(
        (fit["full"]["gap"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("missing gap"))?
            - report.gap)
            .abs()
            < 1e-15
    );
    let n = cities * (H - START) * 3;
    for extra in 0..2 {
        let mut stream = open(&format!("input-8760-{extra}.bin"), cities * H * 3 * ROW_BYTES)?;
        let mut old = open(&format!("forecast{extra}.bin"), n * RECORD)?;
        let mut out = Vec::with_capacity(n * WIDTH * 8);
        let mut add = |v: f64| out.extend(v.to_le_bytes());
        for city in 0..cities {
            stream.seek(SeekFrom::Start(((city * H + START) * 3 * ROW_BYTES) as u64))?;
            for t in START..H {
                let valid = start + t as i64;
                for lead in 0..3 {
                    let r = row(&mut stream, city, valid, lead, (lag(city) + extra).min(24))?;
                    let pilot = r.pilot()?;
                    let input = Input::new(&schema, stamp(city, valid, lead), pilot, r.x())?;
                    let band = fitted.band(input)?;
                    let f = band.forecast();
                    let mut b = [0; RECORD];
                    old.read_exact(&mut b)?;
                    let m = f.median();
                    let summary = [
                        m,
                        f.mean(),
                        f.quantile(0.025)?,
                        f.quantile(0.1)?,
                        f.quantile(0.9)?,
                        f.quantile(0.975)?,
                        f.probability(m - 1., m + 1.)?,
                    ];
                    for (chunk, v) in b[27 * 8..54 * 8]
                        .chunks_exact(8)
                        .zip(summary.into_iter().chain(f.density_ratios()))
                    {
                        ensure!(chunk == v.to_le_bytes(), "prediction changed");
                    }
                    add(city as f64);
                    add(valid as f64);
                    add((lead + 1) as f64);
                    for &v in band.radii() {
                        add(v);
                    }
                    for p in [0.1, 0.5, 0.9] {
                        let [lo, hi] = band.quantile(p)?;
                        let q = f.quantile(p)?;
                        ensure!(lo <= q && q <= hi);
                        add(lo);
                        add(q);
                        add(hi);
                    }
                    let [a, b] = band.cdf(pilot.center())?;
                    add(a);
                    add(f.cdf(pilot.center())?);
                    add(b);
                }
            }
        }
        ensure!(out.len() == n * WIDTH * 8);
        outputs::write_once(&path(&format!("fit-band{extra}.bin"))?, &out)?;
    }
    println!(
        "weights identical, gap {}, {} scalars reproduced, {} optimization bands",
        report.gap,
        n * 2 * 27,
        n * 2
    );
    Ok(())
}
