//! Registered H37, using the isolated archive. This executable never fits to labels after August 2025.
//! It writes every test row, including unobserved hours. See research/2026-12-29/contrast-protocol.md.
use anyhow::{ensure, Context, Result};
use chrono::Datelike;
use rust_weather_ml::{
    clock::{date_start, to_utc, Hour},
    data::{CitySeries, LEADS, N_MODELS},
    stations::STATIONS,
    thermal_contrast::{
        Bands, Case, History, Inputs, Mode, Model, Panel, Report, Sample, Stamp, Verification, Weather, PROVIDERS,
    },
    training::open,
};
use serde_json::json;
use std::{
    array::from_fn,
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

const H: usize = 365 * 24;
const WARM: usize = 366 * 24;
const FIT: usize = 205 * 24;
const CAL: usize = 212 * 24;
const CAL_END: usize = 232 * 24;
const TEST: usize = 239 * 24;
const LOCATIONS: usize = STATIONS.len();
const ANCHORS: &str = "city,hour,lead,truth,v3,half,new,J0,J1,J2,J3,J1_placebo";

fn group(city: usize) -> usize {
    match city {
        0..=3 => 0,
        4..=5 => 1,
        6..=8 => 2,
        9..=12 => 3,
        _ => 4,
    }
}

struct Dataset {
    cities: Vec<CitySeries>,
    rh: Vec<f32>,
    j1: Vec<[f64; LEADS]>,
    first: Hour,
}

impl Dataset {
    fn read(dir: &Path, forecast: &Path) -> Result<Self> {
        let first = date_start("2025-02-01".parse()?);
        let cities = open::load(dir, open::START.parse()?, open::END.parse()?, first)?;
        let rh = open::humidity(dir)?;
        let mut lines = BufReader::new(File::open(forecast)?).lines();
        ensure!(lines.next().context("empty panel")?? == ANCHORS, "invalid panel header");
        let mut j1 = vec![[f64::NAN; LEADS]; LOCATIONS * H];
        let times: Vec<_> = (0..H)
            .map(|t| to_utc(first + t as i64).format("%FT%H").to_string())
            .collect();
        for (c, station) in STATIONS.iter().enumerate() {
            ensure!(cities[c].hour(WARM) == first && cities[c].len() == WARM + H);
            for (t, time) in times.iter().enumerate() {
                for l in 0..LEADS {
                    let line = lines.next().context("truncated reference")??;
                    let a: Vec<_> = line.split(',').collect();
                    ensure!(
                        a.len() == 12 && a[0] == station.slug && a[1] == time && a[2].parse::<usize>()? == l + 1,
                        "invalid or duplicate reference key"
                    );
                    let y = a[3].parse::<f32>()?;
                    let truth = cities[c].obs[WARM + t].temp;
                    ensure!(y == truth || (y.is_nan() && truth.is_nan()), "data versions disagree");
                    let value = a[8].parse::<f32>()?;
                    ensure!(value.is_finite(), "absent J1 anchor");
                    j1[c * H + t][l] = f64::from(value);
                }
            }
        }
        ensure!(lines.next().is_none(), "extra rows");
        Ok(Self { cities, rh, j1, first })
    }

    fn report(&self, c: usize, t: usize) -> Option<Report> {
        let obs = self.cities[c].obs[WARM + t];
        let valid = self.first + t as i64;
        let dew_point =
            (obs.dew.is_finite() && obs.dew <= obs.temp + 0.5 && obs.dew >= -110.).then_some(f64::from(obs.dew));
        obs.temp.is_finite().then_some(Report {
            station: c as u32,
            valid,
            available: valid + 1,
            temperature: f64::from(obs.temp),
            dew_point,
        })
    }

    fn panel(&self, c: usize, t: usize, l: usize, humidity_time: usize, raw: bool) -> Result<Panel> {
        let valid = self.first + t as i64;
        let temp = self.cities[c].temp[WARM + t][l];
        let start = ((c * (WARM + H) + WARM + humidity_time) * LEADS + l) * N_MODELS;
        let humidity = &self.rh[start..start + N_MODELS];
        let paired = from_fn(|i| Weather::new(f64::from(temp[i]), f64::from(humidity[i])).ok());
        let mean = || {
            let known = || temp.iter().copied().filter(|v| v.is_finite());
            known().map(f64::from).sum::<f64>() / known().count() as f64
        };
        let anchor = if raw { mean() } else { self.j1[c * H + t][l] };
        Ok(Panel::nominal(
            Stamp {
                station: c as u32,
                valid,
                issued: valid - 24 * (l as Hour + 1),
            },
            anchor,
            paired,
        )?)
    }

    /// No target from the current or a later row can be reached in the update below.
    fn cases(&self, lead: usize, order: &[usize], raw: bool) -> Result<Vec<Case>> {
        let mut cases = Vec::with_capacity(H * LOCATIONS);
        for c in 0..LOCATIONS {
            let mut memory = History::new(c as u32, lead as u8 + 1, Mode::Nominal)?;
            let mut past = 0;
            for (t, &ht) in order.iter().enumerate() {
                let panel = self.panel(c, t, lead, ht, raw)?;
                let as_of = panel.stamp().issued;
                while self.first + (past as i64) < as_of {
                    if let Some(y) = self.report(c, past) {
                        let q = self.panel(c, past, lead, order[past], raw)?;
                        memory.observe(&q, y, as_of)?;
                    }
                    past += 1;
                }
                cases.push(memory.case(&panel)?);
            }
        }
        Ok(cases)
    }
    /// The report accompanying a sample stays unavailable until its verification.
    fn fitting(&self, cases: &[Case]) -> Vec<Sample> {
        let mut fit = Vec::new();
        for c in 0..LOCATIONS {
            for t in 0..FIT {
                if let Some(report) = self.report(c, t) {
                    fit.push(Sample {
                        case: cases[c * H + t],
                        report,
                    });
                }
            }
        }
        fit
    }

    fn calibrate(&self, cases: &[Case], model: &Model) -> Result<Bands> {
        let mut verified = Vec::new();
        for c in 0..LOCATIONS {
            for t in CAL..CAL_END {
                if let Some(report) = self.report(c, t) {
                    verified.push(Verification {
                        estimate: model.predict(&cases[c * H + t])?,
                        report,
                    });
                }
            }
        }
        Ok(Bands::fit(&verified, self.first + CAL_END as Hour)?)
    }
}

/// Rotate daily blocks within each split and calendar month. Negative controls only.
fn rotation(first: Hour) -> Vec<usize> {
    let mut ix: Vec<_> = (0..H).collect();
    let mut start = 0;
    while start < H {
        let mut stop = start + 24;
        while stop < H
            && ![FIT, CAL, CAL_END, TEST].contains(&stop)
            && to_utc(first + stop as i64).month() == to_utc(first + start as i64).month()
        {
            stop += 24;
        }
        for (i, v) in ix.iter_mut().enumerate().take(stop).skip(start) {
            *v = start + (i - start + 13 * 24) % (stop - start);
        }
        start = stop;
    }
    ix
}

/// For missing reports rotate over observed dates of the same city, month and UTC hour.
/// Only a null learner uses this intentionally broken pairing. Match every real training row.
fn rotate_target(samples: &[Sample]) -> Vec<Sample> {
    let mut ids: BTreeMap<_, Vec<usize>> = BTreeMap::new();
    for (i, s) in samples.iter().enumerate() {
        let y = s.report;
        ids.entry((y.station, to_utc(y.valid).month(), y.valid % 24))
            .or_default()
            .push(i);
    }
    let mut out = samples.to_vec();
    for ix in ids.values() {
        for (k, &i) in ix.iter().enumerate() {
            let s = samples[ix[(k + 13) % ix.len()]];
            out[i].report.temperature = samples[i].case.anchor() + (s.report.temperature - s.case.anchor());
            out[i].report.dew_point = None;
        }
    }
    out
}

fn train(path: &Path, tag: &str, fit: &[Sample], cut: Hour, inputs: Inputs) -> Result<Model> {
    let start = Instant::now();
    let (model, r) = Model::fit(fit, cut, inputs)?;
    let bytes = model.to_bytes();
    fs::write(path.join(format!("{tag}.bin")), &bytes)?;
    let restored = Model::from_bytes(&fs::read(path.join(format!("{tag}.bin")))?)?;
    ensure!(restored.to_bytes() == bytes);
    fs::write(
        path.join(format!("{tag}.json")),
        serde_json::to_string_pretty(&json!({
            "through":to_utc(cut).to_rfc3339(), "clock":"nominal", "used":r.used, "skipped":r.skipped,
            "risk":r.risk, "min_pivot":r.min_pivot, "solve_error":r.max_relative_residual,
            "weights":model.coefficients()
        }))? + "\n",
    )?;
    eprintln!(
        "{tag}: {} rows, max normal equation residual {:.2e}, {:.1}s",
        r.used,
        r.max_relative_residual,
        start.elapsed().as_secs_f64()
    );
    Ok(restored)
}

fn trial(d: &Dataset, folder: &Path, l: usize) -> Result<()> {
    let name = |s: &str| format!("lead{}-{s}", l + 1);
    let cut = d.first + FIT as Hour;
    let order: Vec<_> = (0..H).collect();
    let cases = d.cases(l, &order, false)?;
    let fit = d.fitting(&cases);
    let model = train(folder, &name("primary"), &fit, cut, Inputs::Paired)?;
    let bands = d.calibrate(&cases, &model)?;
    let temperature = train(folder, &name("temperature"), &fit, cut, Inputs::Temperature)?;
    let offset = fit.iter().map(|s| s.report.temperature - s.case.anchor()).sum::<f64>() / fit.len() as f64;
    let placebo = train(
        folder,
        &name("permuted-target"),
        &rotate_target(&fit),
        cut,
        Inputs::Paired,
    )?;
    let mut held = Vec::new();
    for g in 0..5 {
        let subset: Vec<_> = fit
            .iter()
            .copied()
            .filter(|s| group(s.report.station as usize) != g)
            .collect();
        held.push(train(
            folder,
            &name(&format!("leave-{g}")),
            &subset,
            cut,
            Inputs::Paired,
        )?);
    }
    drop(fit);
    let scrambled = d.cases(l, &rotation(d.first), false)?;
    let weather_null = train(
        folder,
        &name("permuted-rh"),
        &d.fitting(&scrambled),
        cut,
        Inputs::Paired,
    )?;
    let independent = d.cases(l, &order, true)?;
    let standalone = train(
        folder,
        &name("standalone"),
        &d.fitting(&independent),
        cut,
        Inputs::Paired,
    )?;
    let path = folder.join(name("rows.csv"));
    let mut w = BufWriter::new(File::create(path.with_extension("part"))?);
    write!(w,"city,hour,lead,truth,j1,raw,offset,primary,unprotected,temperature,standalone,target_null,rh_null,held,c_low,c_high,n")?;
    for j in 0..PROVIDERS {
        write!(w, ",drop{j}")?;
    }
    writeln!(w)?;
    for (c, station) in STATIONS.iter().enumerate() {
        for t in (CAL..CAL_END).chain(TEST..H) {
            let i = c * H + t;
            let x = &cases[i];
            let m = model.predict(x)?;
            if t >= TEST {
                bands.intervals(m)?;
            }
            let y = d.report(c, t).map_or(f64::NAN, |r| r.temperature);
            let [lo, hi] = m.envelope();
            let values = [
                y,
                x.anchor(),
                independent[i].anchor(),
                x.anchor() + offset,
                m.temperature(),
                m.unprotected(),
                temperature.predict(x)?.temperature(),
                standalone.predict(&independent[i])?.temperature(),
                placebo.predict(x)?.temperature(),
                weather_null.predict(&scrambled[i])?.temperature(),
                held[group(c)].predict(x)?.temperature(),
                lo,
                hi,
                x.members() as f64,
            ];
            write!(
                w,
                "{},{},{}",
                station.slug,
                to_utc(d.first + t as Hour).format("%FT%H"),
                l + 1
            )?;
            for v in values {
                write!(w, ",{v}")?;
            }
            for j in 0..PROVIDERS {
                write!(w, ",{}", model.predict(&x.without(j)?)?.temperature())?;
            }
            writeln!(w)?;
        }
    }
    w.flush()?;
    fs::rename(path.with_extension("part"), path)?;
    fs::write(
        folder.join(name("bands.json")),
        serde_json::to_string_pretty(&json!({
            "radii":bands.radii(),"sigma":bands.sigma(),"offset":offset
        }))? + "\n",
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let clock = Instant::now();
    let root = Path::new("data/cache/r35");
    let folder = root.join("h37");
    fs::create_dir_all(&folder)?;
    let d = Dataset::read(
        Path::new("data/cache/pesquisa/dados/explora_ms"),
        &root.join("reference.csv"),
    )?;
    for l in 0..LEADS {
        trial(&d, &folder, l)?;
    }
    eprintln!("done in {:.1}s", clock.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn placebo_preserves_calendar_and_never_crosses_the_cut() {
        let first = date_start("2025-02-01".parse().unwrap());
        let mut ix = rotation(first);
        for (i, &j) in ix.iter().enumerate() {
            assert_eq!(i % 24, j % 24);
            assert_eq!(to_utc(first + i as i64).month(), to_utc(first + j as i64).month());
            for t in [FIT, CAL, CAL_END, TEST] {
                assert_eq!(i < t, j < t);
            }
        }
        ix.sort_unstable();
        assert!(ix.into_iter().eq(0..H));
    }
}
