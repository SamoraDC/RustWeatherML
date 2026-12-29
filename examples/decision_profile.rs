//! Independent assessment of H51 from two strictly separated inputs.
//! Processes the registered two-station fixture or the open 126-day
//! 14-station trial. Refuses a missing row, even for an absent thermometer.
use anyhow::{bail, ensure, Context, Result};
use rust_weather_ml::{
    clock::{parse_hour, Hour},
    data::LEADS,
    evaluation::thresholds::{Key, Plan, Predictions, Target, Values},
    production::release::sha256,
};
use std::{
    env, fs,
    io::{Cursor, Read},
    path::Path,
};

const HOURS: usize = 18 * 168;
const Z80: f64 = 1.2815515655446004;
const Z95: f64 = 1.959963984540054;
fn read(path: &Path, width: usize, n: usize, tag: &[u8; 8]) -> Result<(Cursor<Vec<u8>>, String)> {
    let meta = fs::symlink_metadata(path)?;
    ensure!(
        meta.is_file() && meta.len() as usize == 8 * (1 + n * width),
        "invalid panel file"
    );
    let bytes = fs::read(path)?;
    ensure!(
        bytes.len() == 8 * (1 + n * width) && bytes.starts_with(tag),
        "wrong file schema"
    );
    let hash = sha256(&bytes);
    let mut buf = Cursor::new(bytes);
    buf.set_position(8);
    Ok((buf, hash))
}
fn next(c: &mut Cursor<Vec<u8>>) -> Result<[u8; 8]> {
    let mut b = [0; 8];
    c.read_exact(&mut b)?;
    Ok(b)
}
fn key(c: &mut Cursor<Vec<u8>>) -> Result<Key> {
    Ok(Key {
        station: usize::try_from(u64::from_le_bytes(next(c)?))?,
        valid: Hour::from_le_bytes(next(c)?),
    })
}
fn float(c: &mut Cursor<Vec<u8>>) -> Result<f64> {
    Ok(f64::from_le_bytes(next(c)?))
}
fn target(c: &mut Cursor<Vec<u8>>) -> Result<Target> {
    let key = key(c)?;
    let y = float(c)?;
    let mut reference: Values = Default::default();
    for q in &mut reference {
        let m = float(c)?;
        let s = float(c)?;
        ensure!(s > 0. && s.is_finite(), "invalid reference spread");
        *q = [m - Z95 * s, m - Z80 * s, m, m + Z80 * s, m + Z95 * s];
    }
    Ok(Target {
        key,
        measured: (!y.is_nan()).then_some(y),
        reference,
    })
}
fn candidate(c: &mut Cursor<Vec<u8>>) -> Result<Predictions> {
    let key = key(c)?;
    let mut quantiles: Values = Default::default();
    for value in quantiles.iter_mut().flatten() {
        *value = float(c)?;
    }
    Ok(Predictions { key, quantiles })
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(args.len() == 2, "choose a trial");
    let (dir, m) = match args[1].as_str() {
        "simulated" => ("data/cache/r35/h51-demo", 2_usize),
        "separated" => ("data/cache/r48/h51", 14_usize),
        _ => bail!("unknown trial"),
    };
    let dir = Path::new(dir);
    let first = parse_hour("2025-09-28T00:00").context("hour")?;
    let n = m * HOURS;
    let (mut input, reference_hash) = read(&dir.join("decision-targets.bin"), 3 + 2 * LEADS, n, b"RWMDT001")?;
    let targets = (0..n).map(|_| target(&mut input)).collect::<Result<Vec<_>>>()?;
    let brazil = if m == 14 {
        Some(Plan::new(first, 4, HOURS, targets[..4 * HOURS].to_vec())?)
    } else {
        None
    };
    let all = Plan::new(first, m, HOURS, targets)?;
    let (mut answers, candidate_hash) = read(&dir.join("decision-candidate.bin"), 2 + 5 * LEADS, n, b"RWMDC001")?;
    let p = (0..n).map(|_| candidate(&mut answers)).collect::<Result<Vec<_>>>()?;
    let br = brazil
        .map(|plan| plan.compare(p.iter().take(4 * HOURS).cloned()))
        .transpose()?;
    let report = all.compare(p)?;
    let doc = serde_json::json!({"reference":reference_hash,"candidate":candidate_hash,"all":report,"br":br});
    let out = dir.join("decision-profile.json");
    let bytes = serde_json::to_vec_pretty(&doc)?;
    if out.try_exists()? {
        ensure!(
            fs::symlink_metadata(&out)?.is_file() && fs::read(&out)? == bytes,
            "different prior result"
        );
    } else {
        use std::io::Write;
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&out)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    println!(
        "{} station-hours, {} verified, {} profiles",
        report.scheduled,
        report.observed,
        report.cells.len()
    );
    Ok(())
}
