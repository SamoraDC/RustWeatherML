//! Parse the INMET side of the registered Brazilian field experiment, nominal UTC.
use anyhow::{ensure, Context, Result};
use chrono::{Datelike, NaiveDate};
use ring::digest::{digest, SHA256};
use rust_weather_ml::{
    data::quality::{HourlyReading, TemperatureFilter},
    stations::STATIONS,
    training::outputs,
};
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

const ROOT: &str = "data/cache/r35/h49";
const YEAR: usize = 365 * 24;
#[derive(Deserialize)]
struct Meta {
    sites: Vec<Site>,
    cities: Vec<String>,
}
#[derive(Deserialize)]
struct Site {
    id: String,
    lat: f64,
    lon: f64,
    targets: Vec<usize>,
}
#[derive(Deserialize)]
struct Archive {
    inventory: String,
    sources: BTreeMap<String, Vec<Source>>,
}
#[derive(Deserialize)]
struct Source {
    file: String,
    sha256: String,
    lat: f64,
    lon: f64,
}

fn bytes(name: &str) -> Result<Vec<u8>> {
    let p = format!("{ROOT}/{name}");
    Ok(fs::read(outputs::input(Path::new(&p), &p)?)?)
}

fn km(x: f64, y: f64, u: f64, v: f64) -> f64 {
    let h = |t: f64| (0.5 * t.to_radians()).sin().powi(2);
    12742.
        * (h(x - u) + x.to_radians().cos() * u.to_radians().cos() * h(y - v))
            .clamp(0., 1.)
            .sqrt()
            .asin()
}
fn hash(input: &[u8]) -> String {
    digest(&SHA256, input)
        .as_ref()
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn station(s: &Site, sources: &[Source]) -> Result<Vec<f32>> {
    let mut readings = vec![HourlyReading::Missing; YEAR];
    ensure!(
        s.id.len() == 4 && s.id.chars().all(|x| x.is_ascii_alphanumeric()),
        "bad WMO id"
    );
    let mut cities = vec![];
    for (i, t) in STATIONS.iter().enumerate().take(4) {
        if (15.0..=200.).contains(&km(t.lat, t.lon, s.lat, s.lon)) {
            cities.push(i);
        }
    }
    ensure!(s.targets == cities && !cities.is_empty(), "mismatched geography");
    for (j, file) in sources.iter().enumerate() {
        ensure!(file.file == format!("{}-{j}.csv", s.id) && km(file.lat, file.lon, s.lat, s.lon) <= 1.);
        let raw = bytes(&format!("stations/{}", file.file))?;
        ensure!(file.sha256 == hash(&raw), "unexpected station content");
        let text = std::str::from_utf8(&raw)?;
        let mut lines = text.lines();
        let mut field = || {
            lines
                .next()
                .and_then(|r| r.split(';').nth(1))
                .map(str::trim)
                .context("bad header")
        };
        for _ in 0..3 {
            field()?;
        }
        ensure!(field()? == s.id);
        for coord in [file.lat, file.lon] {
            ensure!((field()?.replace(',', ".").parse::<f64>()? - coord).abs() < 1e-8);
        }
        field()?;
        field()?;
        let names: Vec<_> = lines.next().context("header")?.split(';').collect();
        ensure!(
            names.len() > 7
                && names[0] == "Data"
                && names[1] == "Hora UTC"
                && names[7].contains("BULBO SECO")
                && names[7].contains("°C")
        );
        for line in lines.filter(|l| !l.trim().is_empty()) {
            let mut items = line.split(';');
            let day: NaiveDate = items.next().context("date")?.replace('/', "-").parse()?;
            let clock = items.next().context("hour")?;
            ensure!(
                day.year() == 2025 && clock.len() == 8 && clock.is_ascii() && clock.ends_with("00 UTC"),
                "bad INMET time"
            );
            let hour: usize = clock[..2].parse()?;
            ensure!(hour < 24);
            let t = items.nth(5).context("dry bulb")?.trim();
            if !t.is_empty() {
                let v = t.replace(',', ".").parse::<f32>()?;
                ensure!(v.is_finite());
                if v > -9990. {
                    readings[day.ordinal0() as usize * 24 + hour].add(v);
                }
            }
        }
    }
    let mut filter = TemperatureFilter::default();
    Ok(readings
        .into_iter()
        .map(|x| filter.hour(x.value()).value().unwrap_or(f32::NAN))
        .collect())
}
fn main() -> Result<()> {
    let inventory = bytes("inventory.json")?;
    let meta: Meta = serde_json::from_slice(&inventory)?;
    let files: Archive = serde_json::from_slice(&bytes("sources.json")?)?;
    ensure!(hash(&inventory) == files.inventory && meta.sites.len() == 51);
    ensure!(meta
        .cities
        .iter()
        .map(String::as_str)
        .eq(STATIONS.iter().take(4).map(|s| s.slug)));
    ensure!(
        meta.sites.iter().map(|s| &s.id).eq(files.sources.keys()),
        "station key order"
    );
    let mut buf = Vec::new();
    let mut finite = 0;
    for s in &meta.sites {
        let rows = station(s, &files.sources[&s.id]).with_context(|| s.id.clone())?;
        finite += rows.iter().filter(|x| x.is_finite()).count();
        for v in rows {
            buf.extend(v.to_le_bytes());
        }
    }
    ensure!(buf.len() == 51 * YEAR * 4);
    outputs::write_once(&Path::new(ROOT).join("peers.f32"), &buf)?;
    println!(
        "INMET 2025, {} stations, {finite} temperatures, {}",
        meta.sites.len(),
        hash(&buf)
    );
    Ok(())
}
