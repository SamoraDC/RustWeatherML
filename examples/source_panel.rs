//! Rebuild the distant-station training grid with a causal thermometer filter.
//! Open years only. Annual INMET ZIP containers have been converted to UTF-8
//! by research/2026-12-29/source_files.py without changing any row.
use anyhow::{ensure, Context, Result};
use chrono::{Datelike, Days, NaiveDate};
use flate2::read::GzDecoder;
use rust_weather_ml::{
    clock::{date_start, to_utc},
    data::{
        observations as obs,
        open_meteo::{MODELS, PHYS},
        quality::{self, HourlyReading, TemperatureFilter},
    },
    stations::{Source, STATIONS},
    training::outputs,
};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Read,
    path::Path,
};

const DATA: &str = "data/cache/pesquisa/dados";
const OUT: &str = "data/cache/r35/sources";
const HOURS: usize = 365 * 24;
const WIDTH: usize = 1 + 3 * (7 + 7);
const UNIT: [&str; 7] = ["°C", "%", "m/s", "°", "m/s", "hPa", "W/m²"];
#[derive(Deserialize)]
struct Site {
    name: String,
    source: String,
    lat: f64,
    lon: f64,
    nearest_km: f64,
}
#[derive(Deserialize)]
struct Plan {
    sites: Vec<Site>,
    start: String,
    exclusive: String,
    models: Vec<String>,
    phys: Vec<String>,
}
#[derive(Deserialize)]
struct Record {
    utc_offset_seconds: i32,
    latitude: f64,
    longitude: f64,
    hourly_units: HashMap<String, String>,
    hourly: Weather,
}
#[derive(Deserialize)]
struct Weather {
    time: Vec<String>,
    #[serde(flatten)]
    values: HashMap<String, Vec<Option<f32>>>,
}

fn text(path: &Path) -> Result<String> {
    ensure!(
        fs::symlink_metadata(path)?.is_file(),
        "expected ordinary local data file"
    );
    let mut s = String::new();
    if path.extension().is_some_and(|ext| ext == "gz") {
        GzDecoder::new(File::open(path)?).read_to_string(&mut s)?;
    } else {
        File::open(path)?.read_to_string(&mut s)?;
    }
    Ok(s)
}
fn km(x: f64, y: f64, u: f64, v: f64) -> f64 {
    let a = ((x - u).to_radians() / 2.).sin().powi(2);
    let b = x.to_radians().cos() * u.to_radians().cos() * ((y - v).to_radians() / 2.).sin().powi(2);
    12742. * (a + b).sqrt().min(1.).asin()
}

fn thermometer(q: &Site, start: NaiveDate) -> Result<Vec<f32>> {
    let mut rows = vec![HourlyReading::Missing; HOURS];
    let mut add = |day: NaiveDate, hour: u32, value: Option<f32>| -> Result<()> {
        ensure!(hour < 24);
        let h = (day - start).num_days() * 24 + i64::from(hour);
        if let (Some(x), Some(slot)) = (value, usize::try_from(h).ok().and_then(|k| rows.get_mut(k))) {
            slot.add(x);
        }
        Ok(())
    };
    for year in [2024, 2025] {
        let s = &q.name;
        if q.source == "inmet" {
            let raw = text(&Path::new(OUT).join(format!("inmet/{s}_{year}.csv")))?;
            let mut lines = raw.lines();
            ensure!(lines
                .nth(8)
                .and_then(|h| h.split(';').nth(7))
                .is_some_and(|x| x.contains("BULBO SECO") && x.contains("°C")));
            for line in lines.filter(|v| !v.trim().is_empty()) {
                let mut fields = line.split(';');
                let date = fields.next().context("date")?.replace('/', "-").parse::<NaiveDate>()?;
                ensure!(date.year() == year);
                let time = fields
                    .next()
                    .and_then(|v| v.split_whitespace().next())
                    .context("time")?;
                ensure!(time.len() == 4 && time.ends_with("00") && time.is_ascii());
                let t = fields.nth(5).context("temperature")?.trim().replace(',', ".");
                let value = if t.is_empty() {
                    None
                } else {
                    Some(t.parse::<f32>()?).filter(|x| *x > -9990.)
                };
                add(date, time[..2].parse()?, value)?;
            }
        } else {
            ensure!(q.source == "meteostat");
            let raw = text(&Path::new(DATA).join(format!("meteostat_pool/{s}_{year}.csv.gz")))?;
            let mut lines = raw.lines();
            let header: Vec<_> = lines.next().context("header")?.split(',').collect();
            let pos = |k: &str| header.iter().position(|x| *x == k).with_context(|| format!("no {k}"));
            if !header.contains(&"temp") {
                continue;
            }
            let (y, m, d, h, t, flag) = (
                pos("year")?,
                pos("month")?,
                pos("day")?,
                pos("hour")?,
                pos("temp")?,
                pos("temp_source")?,
            );
            for line in lines.filter(|v| !v.trim().is_empty()) {
                let cells: Vec<_> = line.split(',').collect();
                ensure!(cells.len() == header.len() && cells[y].parse::<i32>()? == year);
                let day = NaiveDate::from_ymd_opt(year, cells[m].parse()?, cells[d].parse()?).context("date")?;
                let value = if quality::thermometer(cells[flag]) && !cells[t].is_empty() {
                    Some(cells[t].parse()?)
                } else {
                    None
                };
                add(day, cells[h].parse()?, value)?;
            }
        }
    }
    let mut filter = TemperatureFilter::default();
    Ok(rows
        .into_iter()
        .map(|v| filter.hour(v.value()).value().unwrap_or(f32::NAN))
        .collect())
}

fn weather(q: &Site, start: NaiveDate, clock: &[String], rows: &mut [[f32; WIDTH]]) -> Result<()> {
    for i in (0..365).step_by(56) {
        let a = start + Days::new(i as u64);
        let j = (i + 56).min(365);
        let b = start + Days::new(j as u64 - 1);
        let l = 24 * i;
        let r = 24 * j;
        for group in ["pool_t", "pool_f"] {
            let file = Path::new(DATA).join(format!("previas/{group}/{}_{a}_{b}.json", q.name));
            let mut data: Record = serde_json::from_str(&text(&file)?)?;
            ensure!(
                data.utc_offset_seconds == 0 && data.hourly.time == clock[l..r],
                "calendar in {}",
                file.display()
            );
            ensure!(
                km(q.lat, q.lon, data.latitude, data.longitude) < 100.,
                "wrong grid in {}",
                file.display()
            );
            for day in 1..=3 {
                for k in 0..7 {
                    let (name, unit, col) = if group == "pool_t" {
                        (format!("temperature_2m_previous_day{day}_{}", MODELS[k].api), "°C", k)
                    } else {
                        (format!("{}_previous_day{day}", PHYS[k].1), UNIT[k], k + 7)
                    };
                    ensure!(
                        data.hourly_units.get(&name).is_some_and(|u| u == unit),
                        "unexpected unit for {name}"
                    );
                    let values = data.hourly.values.remove(&name).context("missing weather series")?;
                    ensure!(values.len() == r - l, "partial series");
                    for (row, value) in rows[l..r].iter_mut().zip(values) {
                        if let Some(v) = value {
                            ensure!(v.is_finite());
                            row[1 + 14 * (day - 1) + col] = v;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
fn city_archive() -> Result<Vec<u8>> {
    let start = date_start("2024-02-01".parse()?);
    let n = (date_start("2026-01-01".parse()?) - start) as usize;
    let mut bytes = Vec::with_capacity(n * STATIONS.len() * 4);
    for station in STATIONS {
        let values = match station.source {
            Source::Metar { iem, .. } => {
                let mut all = Vec::new();
                for year in [2024, 2025] {
                    let raw = text(&Path::new(DATA).join(format!("metar/{iem}_{year}.csv.gz")))?;
                    let mut by_site = obs::parse_iem(&raw);
                    let readings = by_site.remove(iem).context("missing station")?;
                    ensure!(
                        by_site.is_empty() && readings.iter().all(|v| to_utc(v.minute.div_euclid(60)).year() == year)
                    );
                    all.extend(readings);
                }
                obs::hourly(&all, start, n)
            }
            Source::Meteostat(id) => {
                let mut csv = String::new();
                for year in [2024, 2025] {
                    let annual = text(&Path::new("data/cache/meteostat").join(format!("{id}_{year}_full.csv.gz")))?;
                    let mut annual = annual.lines();
                    let header = annual.next().context("header")?;
                    if csv.is_empty() {
                        writeln_to_string(&mut csv, header);
                    } else {
                        ensure!(csv.lines().next() == Some(header));
                    }
                    for v in annual.filter(|l| !l.is_empty()) {
                        ensure!(v.split(',').next().context("year")?.parse::<i32>()? == year);
                        writeln_to_string(&mut csv, v);
                    }
                }
                obs::parse_meteostat(&csv, start, n)
            }
        };
        for o in values {
            bytes.extend_from_slice(&o.temp.to_le_bytes())
        }
    }
    Ok(bytes)
}
fn writeln_to_string(out: &mut String, line: &str) {
    out.push_str(line);
    out.push('\n');
}
fn main() -> Result<()> {
    let home = Path::new(OUT);
    let plan: Plan = serde_json::from_str(&text(&home.join("manifest.json"))?)?;
    ensure!(plan.start == "2024-08-01" && plan.exclusive == "2025-08-01" && plan.sites.len() == 73);
    ensure!(plan.models == MODELS.map(|m| m.api) && plan.phys == PHYS.map(|p| p.1)[..7]);
    let start = plan.start.parse::<NaiveDate>()?;
    let clock: Vec<_> = (0..HOURS)
        .map(|i| to_utc(date_start(start) + i as i64).format("%FT%H:%M").to_string())
        .collect();
    let mut bytes = Vec::with_capacity(73 * HOURS * WIDTH * 4);
    for q in plan.sites {
        ensure!(q.nearest_km >= 150. && q.name.chars().all(|c| c.is_ascii_alphanumeric()));
        ensure!(STATIONS.iter().all(|s| km(q.lat, q.lon, s.lat, s.lon) >= 150.));
        let labels = thermometer(&q, start).with_context(|| q.name.clone())?;
        let mut rows = vec![[f32::NAN; WIDTH]; HOURS];
        for (row, t) in rows.iter_mut().zip(labels) {
            row[0] = t;
        }
        weather(&q, start, &clock, &mut rows).with_context(|| q.name.clone())?;
        for v in rows.iter().flatten() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let cache = Path::new("data/cache");
    outputs::write_once(&outputs::artifact(cache, &home.join("pool.f32"))?, &bytes)?;
    outputs::write_once(&outputs::artifact(cache, &home.join("city.f32"))?, &city_archive()?)?;
    println!(
        "{} values for the 73 stations and the separate city archive",
        bytes.len() / 4
    );
    Ok(())
}
