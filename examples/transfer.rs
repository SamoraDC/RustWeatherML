//! Amendment 43. A deliberately independent D2 guide for the transfer challenge.
//! The first 13 records are the project cities without Oslo. No original fitted artifact is read.
use anyhow::{ensure, Context, Result};
use chrono::Datelike;
use rust_weather_ml::{
    clock::{date_start, to_utc},
    models::nowcast::Nowcast,
    stations::STATIONS,
    thermal_bridge::{gaussian_crps, Guide, Input, Model, Observation, Sample, Slot, Variant, HISTORY},
    training::nowcast::{self, Record},
};
use serde::Deserialize;
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

const TRAIN: usize = 13;
const HOURS: usize = 365 * 24;
const WARM: usize = 32 * 24;
const START: usize = 184 * 24;
const END: usize = START + 25 * 168;
const FIT: usize = START - 7 * 24;
const ARMS: [Variant; 4] = [Variant::Full, Variant::LevelOnly, Variant::Rotated, Variant::Null];

#[derive(Deserialize)]
struct Manifest {
    begin: String,
    exclusive: String,
    hours: usize,
    stations: Vec<Site>,
}
#[derive(Deserialize)]
struct Site {
    name: String,
    source: String,
    eligible: bool,
    index: usize,
    lon: f64,
    lat: f64,
    nearest_km: f64,
}

/// A target u is anchored at u−48 h and only uses observations through u−72 h.
/// Three prior errors with mean zero and RMS 1.5 stabilize an empty or near-empty history.
fn anchor(raw: &[f64], y: &[f32], u: usize) -> (f64, f64) {
    let (mut sum, mut square, mut n) = (0., 3. * 2.25, 3.);
    for k in 3..=30 {
        let Some(v) = u.checked_sub(24 * k) else { break };
        if y[v].is_finite() {
            let e = f64::from(y[v]) - raw[v];
            sum += e;
            square += e * e;
            n += 1.;
        }
    }
    let bias = sum / n;
    (raw[u] + bias, (square / n - bias * bias).max(0.).sqrt().clamp(0.25, 4.))
}

struct Diary {
    first: i64,
    id: u32,
    y: Vec<f32>,
    guide: Vec<Guide>,
    residuals: Record,
}

impl Diary {
    fn new(id: u32, first: i64, lon: f64, raw: &[f64], y: Vec<f32>) -> Self {
        let guide: Vec<_> = (0..raw.len())
            .map(|t| {
                let valid = first + t as i64;
                let (celsius, scale) = anchor(raw, &y, t);
                Guide {
                    station: id,
                    valid,
                    made: valid - 48,
                    received: valid - 48,
                    celsius,
                    scale,
                }
            })
            .collect();
        let errors = guide
            .iter()
            .zip(&y)
            .map(|(q, y)| (f64::from(*y) - q.celsius) as f32)
            .collect();
        let solar = (0..raw.len())
            .map(|t| (((first + t as i64).rem_euclid(24) as f64 + lon / 15.).rem_euclid(24.) as f32) as usize % 24)
            .collect();
        Self {
            first,
            id,
            y,
            guide,
            residuals: Record { errors, solar },
        }
    }
    fn reference(&self) -> Record {
        Record {
            errors: self.residuals.errors[WARM..FIT].to_vec(),
            solar: self.residuals.solar[WARM..FIT].to_vec(),
        }
    }
    fn report(&self, t: usize) -> Option<Observation> {
        self.y[t].is_finite().then_some(Observation {
            station: self.id,
            valid: self.first + t as i64,
            received: self.first + t as i64 + 1,
            celsius: f64::from(self.y[t]),
        })
    }
    fn query(&self, issue: usize, j: usize, t: usize) -> Input {
        Input {
            issued: self.first + issue as i64,
            history: from_fn(|k| Slot {
                guide: self.guide[j - k],
                report: self.report(j - k),
            }),
            target: self.guide[t],
            two_hours_before: self.guide[t - 2],
            solar_hour_at_report: self.residuals.solar[j] as u8,
        }
    }
    fn slopes(&self, j: usize, t: usize, rotation: &[usize]) -> [f64; 9] {
        from_fn(|k| {
            let h = if k == 8 { t } else { j - k };
            let v = |u: usize| self.guide[rotation[u]].celsius;
            ((v(h) - v(h - 2)) / 2.).clamp(-3., 3.)
        })
    }
    fn samples(&self, gap: usize, kind: Variant, rotation: &[usize], dest: &mut Vec<Sample>) -> Result<()> {
        for j in WARM + HISTORY - 1..FIT - gap {
            let t = j + gap;
            if !self.y[j].is_finite() {
                continue;
            }
            let Some(mut truth) = self.report(t) else {
                continue;
            };
            if kind == Variant::Null {
                let proxy = self.residuals.errors[rotation[t]];
                if !proxy.is_finite() {
                    continue;
                }
                truth.celsius = self.guide[t].celsius + f64::from(proxy);
            }
            let ctrl = (kind == Variant::Rotated).then(|| self.slopes(j, t, rotation));
            dest.push(self.query(j + 1, j, t).nominal(kind, ctrl)?.label(truth)?);
        }
        Ok(())
    }
}

/// Permutation only used by the two explicitly named negative controls.
fn rotation(first: i64) -> Vec<usize> {
    let mut perm: Vec<_> = (0..HOURS).collect();
    let mut a = 0;
    while a < HOURS {
        let month = to_utc(first + a as i64).month();
        let mut b = a + 24;
        while b < HOURS && ![WARM, FIT, START, END].contains(&b) && to_utc(first + b as i64).month() == month {
            b += 24;
        }
        for (i, v) in perm[a..b].iter_mut().enumerate() {
            *v = a + (i + 13 * 24) % (b - a);
        }
        a = b;
    }
    perm
}

fn diaries(dir: &Path, first: i64, fit: bool) -> Result<Vec<Diary>> {
    use std::io::{Read, Seek, SeekFrom};
    let meta: Manifest = serde_json::from_slice(&fs::read(dir.join("metadata.json"))?)?;
    ensure!(
        meta.begin == "2024-08-01"
            && meta.exclusive == "2025-08-01"
            && meta.hours == HOURS
            && meta.stations.len() == TRAIN + 76
    );
    let mut file = File::open(dir.join("temperature.f32"))?;
    ensure!(file.metadata()?.len() as usize == meta.stations.len() * HOURS * 32);
    let mut data = Vec::new();
    let mut names = std::collections::HashSet::new();
    for (i, s) in meta.stations.iter().enumerate() {
        ensure!(names.insert(&s.name) && s.lon.abs() <= 180. && s.lat.abs() <= 90.);
        if i < TRAIN {
            let idx = if i < 8 { i } else { i + 1 };
            let original = &STATIONS[idx];
            ensure!(
                s.index == idx
                    && s.name == original.slug
                    && s.source == "city"
                    && !s.eligible
                    && (s.lat - original.lat).abs() < 0.01
                    && (s.lon - original.lon).abs() < 0.01,
                "unexpected training city {}",
                s.name
            );
        } else {
            ensure!(matches!(s.source.as_str(), "inmet" | "meteostat") && s.eligible == (s.nearest_km >= 150.));
            if fit || !s.eligible {
                continue;
            }
        }
        let size = if fit { FIT } else { HOURS };
        let mut bytes = vec![0u8; size * 32];
        file.seek(SeekFrom::Start((i * HOURS * 32) as u64))?;
        file.read_exact(&mut bytes)?;
        let (mut y, mut raw) = (Vec::with_capacity(size), Vec::with_capacity(size));
        for row in bytes.chunks_exact(32) {
            let a: [f32; 8] = from_fn(|j| f32::from_le_bytes(row[4 * j..4 * j + 4].try_into().unwrap()));
            ensure!(a.iter().all(|x| x.is_nan() || (-100.0..=80.).contains(x)));
            y.push(a[0]);
            let mut sum = 0.;
            let mut n = 0;
            for &x in &a[1..] {
                if x.is_finite() {
                    sum += f64::from(x);
                    n += 1;
                }
            }
            ensure!(n >= 3, "missing guide {} hour {}", s.name, y.len() - 1);
            raw.push(sum / f64::from(n));
        }
        data.push(Diary::new(i as u32, first, s.lon, &raw, y));
    }
    Ok(data)
}

fn fit(archives: &[Diary], out: &Path, rotation: &[usize]) -> Result<()> {
    ensure!(archives.len() == TRAIN && archives.iter().all(|a| a.y.len() == FIT));
    let five = nowcast::fit(&archives.iter().map(Diary::reference).collect::<Vec<_>>());
    fs::write(out.join("five.json"), serde_json::to_vec(&five)?)?;
    let mut rows = vec![];
    for gap in 2..=7 {
        for kind in ARMS {
            let mut samples = Vec::with_capacity(archives.len() * FIT);
            for city in archives {
                city.samples(gap, kind, rotation, &mut samples)?;
            }
            let (model, stats) = Model::fit(&samples, archives[0].first + FIT as i64 + 1)?;
            let bytes = model.to_bytes();
            ensure!(Model::from_bytes(&bytes)?.to_bytes() == bytes);
            let stem = format!("gap{gap}-{kind:?}");
            fs::write(out.join(format!("{stem}.bin")), bytes)?;
            rows.push(
                serde_json::json!({"arm":stem,"n":stats.rows,"objective0":stats.initial_objective,
                "objective":stats.final_objective,"norm":stats.gradient_mapping_norm,"iterations":stats.iterations,
                "budget":[stats.location_budget,stats.scale_budget]}),
            );
            eprintln!(
                "{stem} {} rows, {} steps, objective {:.6} -> {:.6}, stationarity {:.6}",
                stats.rows,
                stats.iterations,
                stats.initial_objective,
                stats.final_objective,
                stats.gradient_mapping_norm
            );
        }
    }
    fs::write(out.join("fit.json"), serde_json::to_vec_pretty(&rows)?)?;
    Ok(())
}

fn score(data: &[Diary], out: &Path, rotation: &[usize]) -> Result<()> {
    let five: Nowcast = serde_json::from_slice(&fs::read(out.join("five.json"))?)?;
    let mut files = Vec::new();
    for lag in 1..=2 {
        files.push(BufWriter::with_capacity(
            65536,
            File::create_new(out.join(format!("lag{lag}.f64")))?,
        ));
    }
    let mut rows = [0usize; 2];
    let models: Vec<Vec<_>> = (2..=7)
        .map(|gap| {
            ARMS.iter()
                .map(|arm| {
                    let m = Model::from_bytes(&fs::read(out.join(format!("gap{gap}-{arm:?}.bin")))?)?;
                    ensure!(m.gap() == gap && m.variant() == *arm);
                    Ok(m)
                })
                .collect::<Result<_>>()
        })
        .collect::<Result<_>>()?;
    for a in data {
        for lag in 1..=2 {
            let node = &mut files[lag - 1];
            for issue in START..END {
                let j = issue - lag;
                if !a.y[j].is_finite() {
                    continue;
                }
                for gap in lag + 1..=7 {
                    let t = j + gap;
                    if !a.y[t].is_finite() {
                        continue;
                    }
                    let truth = f64::from(a.y[t]);
                    let query = a.query(issue, j, t);
                    let solar = a.residuals.solar[j];
                    let (dm, rs) = five.after(&a.residuals.errors, j, solar, gap);
                    let g = query.target;
                    let m = g.celsius + f64::from(dm);
                    let s = g.scale * f64::from(rs);
                    let arm = &models[gap - 2];
                    let full = arm[0].predict(&query.nominal(Variant::Full, None)?)?;
                    let crps = gaussian_crps(full.celsius, full.scale, truth)?;
                    for v in [
                        f64::from(a.id),
                        (issue - START) as f64,
                        gap as f64,
                        lag as f64,
                        truth,
                        solar as f64,
                        g.celsius,
                        g.scale,
                        m,
                        s,
                        full.celsius,
                        full.scale,
                        crps,
                    ] {
                        node.write_all(&v.to_le_bytes())?;
                    }
                    if lag == 1 {
                        for ctrl in &arm[1..] {
                            let slopes = (ctrl.variant() == Variant::Rotated).then(|| a.slopes(j, t, rotation));
                            let adjusted = ctrl.predict(&query.nominal(ctrl.variant(), slopes)?)?;
                            node.write_all(&adjusted.celsius.to_le_bytes())?;
                            node.write_all(&adjusted.scale.to_le_bytes())?;
                        }
                    }
                    rows[lag - 1] += 1;
                }
            }
        }
    }
    for x in &mut files {
        x.flush()?;
    }
    eprintln!("primary and late counts {rows:?}");
    Ok(())
}

fn main() -> Result<()> {
    let folder = Path::new("data/cache/r35/transfer");
    let first = date_start("2024-08-01".parse()?);
    ensure!(date_start("2025-02-01".parse()?) == first + START as i64);
    let dest = folder.join("fits");
    let rotation = rotation(first);
    match std::env::args().nth(1).as_deref() {
        Some("fit") => {
            let data = diaries(folder, first, true)?;
            fs::create_dir(&dest).context("refusing to overwrite fits")?;
            fit(&data, &dest, &rotation)
        }
        Some("verify") => score(&diaries(folder, first, false)?, &dest, &rotation),
        _ => anyhow::bail!("use fit or verify"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canary_breaks_with_a_single_leaked_report() {
        let u = WARM + 48;
        let raw = vec![18.; u + 24];
        let mut y = vec![20f32; u + 24];
        let allowed = anchor(&raw, &y, u);
        let leaky = |v: &[f32]| anchor(&raw, v, u).0 + f64::from(v[u]) - raw[u];
        let trap = leaky(&y);
        y[u - 71..].fill(9.);
        assert_eq!(allowed, anchor(&raw, &y, u));
        assert_ne!(trap, leaky(&y));
        y[u - 72] = 12.;
        assert_ne!(allowed, anchor(&raw, &y, u));
        y.fill(f32::NAN);
        assert_eq!(anchor(&raw, &y, u), (18., 1.5));
    }

    #[test]
    fn no_post_issue_report_can_change_inputs() {
        let raw = vec![16.; START + 48];
        let mut y = vec![15.; raw.len()];
        let new = |v| Diary::new(1, 0, 45., &raw, v);
        let before = new(y.clone());
        y[START..].fill(-40.);
        let after = new(y);
        for gap in 2..=7 {
            let read = |d: &Diary| d.query(START, START - 1, START - 1 + gap);
            let x = read(&before);
            let z = read(&after);
            assert_eq!(x.target.celsius, z.target.celsius);
            assert_eq!(x.target.scale, z.target.scale);
            assert_eq!(x.recorded().unwrap().geometry(), z.recorded().unwrap().geometry());
            assert_eq!(before.residuals.errors[..START], after.residuals.errors[..START]);
        }
    }

    #[test]
    fn controls_cannot_cross_the_fold() {
        let first = date_start("2024-08-01".parse().unwrap());
        let p = rotation(first);
        for w in [0, WARM, FIT, START, END, HOURS].windows(2) {
            let mut mapped = p[w[0]..w[1]].to_vec();
            mapped.sort_unstable();
            assert_eq!(mapped, (w[0]..w[1]).collect::<Vec<_>>());
        }
        assert!(p.iter().enumerate().all(|(i, &j)| i % 24 == j % 24));
    }
}
