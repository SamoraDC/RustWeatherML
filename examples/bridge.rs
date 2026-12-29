//! Open nominal replay of a joint location and scale update, Amendment 41.
//! Only already-written day-1 forecasts are exchanged. No credentials or remote access.
#[path = "support/propagation.rs"]
mod propagation;
mod support;
use anyhow::{ensure, Context, Result};
use rust_weather_ml::{
    clock::date_start,
    data::CitySeries,
    features::hourly::Hourly,
    models::nowcast::Nowcast,
    stations::STATIONS,
    thermal_bridge::{
        correction_score, gaussian_crps, Guide, Input, Model, Observation, Sample, Slot, Variant, HISTORY,
    },
    training::{
        nowcast::{self, Record},
        open,
    },
};
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use support::{FIT, HOURS, OCT, OFFSET};

const ARMS: [Variant; 4] = [Variant::Full, Variant::LevelOnly, Variant::Rotated, Variant::Null];

struct Archive {
    first: i64,
    id: u32,
    mean: Vec<f32>,
    sd: Vec<f64>,
    y: Vec<f32>,
    clock: Record,
}

impl Archive {
    fn from_open(c: &CitySeries, id: usize, m: &[[f32; 3]], buf: &[u8]) -> Self {
        let sat = Hourly::new(id, &STATIONS[id], c);
        let solar = (0..HOURS).map(|t| sat.sun(OFFSET + t).0 as usize).collect();
        let mean: Vec<_> = m.iter().map(|q| q[0]).collect();
        let y: Vec<_> = (0..HOURS).map(|t| c.obs[OFFSET + t].temp).collect();
        let errors = y.iter().zip(&mean).map(|(y, m)| y - m).collect();
        let sd = (0..HOURS)
            .map(|t| {
                let start = ((id * HOURS + t) * 3) * 8 + 4;
                f64::from(f32::from_le_bytes(buf[start..start + 4].try_into().unwrap()))
            })
            .collect();
        Self {
            first: c.hour(OFFSET),
            id: id as u32,
            mean,
            y,
            sd,
            clock: Record { errors, solar },
        }
    }
    fn train(&self) -> Record {
        Record {
            errors: self.clock.errors[..FIT].to_vec(),
            solar: self.clock.solar[..FIT].to_vec(),
        }
    }
    fn guide(&self, t: usize) -> Guide {
        let valid = self.first + t as i64;
        // Proxy only. Nominal mode is saved in every fitted artifact.
        Guide {
            station: self.id,
            valid,
            made: valid - 24,
            received: valid - 24,
            celsius: self.mean[t].into(),
            scale: self.sd[t],
        }
    }
    fn report(&self, t: usize) -> Option<Observation> {
        let valid = self.first + t as i64;
        self.y[t].is_finite().then_some(Observation {
            station: self.id,
            valid,
            received: valid + 1,
            celsius: self.y[t].into(),
        })
    }
    fn frame(&self, issue: usize, j: usize, t: usize) -> Input {
        Input {
            issued: self.first + issue as i64,
            history: from_fn(|k| Slot {
                guide: self.guide(j - k),
                report: self.report(j - k),
            }),
            target: self.guide(t),
            two_hours_before: self.guide(t - 2),
            solar_hour_at_report: self.clock.solar[j] as u8,
        }
    }
    fn slopes(&self, j: usize, t: usize, rotation: &[usize]) -> [f64; 9] {
        from_fn(|k| {
            let end = if k == 8 { t } else { j - k };
            let p = |h: usize| f64::from(self.mean[rotation[h]]);
            ((p(end) - p(end - 2)) / 2.).clamp(-3., 3.)
        })
    }
    fn rows(&self, gap: usize, kind: Variant, other: &[usize], dest: &mut Vec<Sample>) -> Result<()> {
        for j in HISTORY - 1..FIT - gap {
            let t = j + gap;
            if !self.y[j].is_finite() {
                continue;
            }
            let Some(mut truth) = self.report(t) else { continue };
            if kind == Variant::Null {
                let proxy = self.clock.errors[other[t]];
                if !proxy.is_finite() {
                    continue;
                }
                truth.celsius = f64::from(self.mean[t]) + f64::from(proxy);
            }
            let ctrl = (kind == Variant::Rotated).then(|| self.slopes(j, t, other));
            let sample = self.frame(j + 1, j, t).nominal(kind, ctrl)?.label(truth)?;
            dest.push(sample);
        }
        Ok(())
    }
}

fn fit(archives: &[Archive], out: &Path, rotation: &[usize]) -> Result<()> {
    let mut rows = vec![];
    for gap in 2..=7 {
        for kind in ARMS {
            let mut samples = Vec::with_capacity(archives.len() * FIT);
            for city in archives {
                city.rows(gap, kind, rotation, &mut samples)?;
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

fn scores(archives: &[Archive], out: &Path, rotation: &[usize], reference: &Nowcast) -> Result<()> {
    let mut csv = BufWriter::new(File::create(out.join("predictions.csv"))?);
    let mut lagged = BufWriter::new(File::create(out.join("lagged.csv"))?);
    writeln!(csv,"city,issue,h,solar,truth,anchor,s0,base,sbase,full,sfull,no_phase,sno_phase,rotate,srotate,null,snull,crps,decision,delay,reliability,extrapolated,clamped,delete,delete_sd,spike,spike_sd,half,half_sd,double,double_sd,base_delete,base_spike")?;
    writeln!(lagged, "city,issue,h,truth,base,sbase,full,sfull")?;
    for gap in 2..=7 {
        let models: Vec<_> = ARMS
            .iter()
            .map(|kind| -> Result<Model> {
                let b = fs::read(out.join(format!("gap{gap}-{kind:?}.bin")))?;
                let model = Model::from_bytes(&b)?;
                ensure!(model.variant() == *kind && model.gap() as usize == gap);
                Ok(model)
            })
            .collect::<Result<_>>()?;
        for a in archives {
            for lag in 1..=2 {
                if lag >= gap {
                    continue;
                }
                let h = gap - lag;
                for issue in OCT..HOURS - h {
                    let j = issue - lag;
                    let t = issue + h;
                    if !a.y[j].is_finite() || !a.y[t].is_finite() {
                        continue;
                    }
                    let input = a.frame(issue, j, t);
                    let solar = a.clock.solar[j];
                    let truth = f64::from(a.y[t]);
                    let anchor = f64::from(a.mean[t]);
                    let base = |errors: &[f32], end| {
                        let (x, s) = reference.after(errors, end, solar, gap);
                        (anchor + f64::from(x), a.sd[t] * f64::from(s))
                    };
                    let (m, s) = base(&a.clock.errors, j);
                    let primary = |v: &Input| models[0].predict(&v.nominal(Variant::Full, None)?);
                    let full = primary(&input)?;
                    if lag == 2 {
                        writeln!(
                            lagged,
                            "{},{},{h},{truth},{m},{s},{},{}",
                            a.id,
                            issue - OCT,
                            full.celsius,
                            full.scale
                        )?;
                        continue;
                    }
                    write!(
                        csv,
                        "{},{},{h},{solar},{truth},{anchor},{},{m},{s},{},{}",
                        a.id,
                        issue - OCT,
                        a.sd[t],
                        full.celsius,
                        full.scale
                    )?;
                    for model in &models[1..] {
                        let ctrl = (model.variant() == Variant::Rotated).then(|| a.slopes(j, t, rotation));
                        let rev = model.predict(&input.nominal(model.variant(), ctrl)?)?;
                        write!(csv, ",{},{}", rev.celsius, rev.scale)?;
                    }
                    let g = full.geometry;
                    let crps = gaussian_crps(full.celsius, full.scale, truth)?;
                    let decision = correction_score(anchor, full.celsius, full.scale, truth)?;
                    write!(
                        csv,
                        ",{crps},{decision},{},{},{},{}",
                        g.displacement_hours,
                        g.reliability,
                        u8::from(g.outside_slope_range),
                        u8::from(full.scale_clamped)
                    )?;
                    let mut deleted = input.clone();
                    deleted.history[1].report = None;
                    let mut spike = input.clone();
                    spike.history[0].report.as_mut().context("report")?.celsius += 8.;
                    let stress = |factor: f64| {
                        let mut copy = input.clone();
                        copy.target.scale *= factor;
                        copy.two_hours_before.scale *= factor;
                        for h in &mut copy.history {
                            h.guide.scale *= factor;
                        }
                        copy
                    };
                    for case in [deleted, spike, stress(0.5), stress(2.)] {
                        let revision = primary(&case)?;
                        write!(csv, ",{},{}", revision.celsius, revision.scale)?;
                    }
                    let mut previous = [0.; HISTORY];
                    previous.copy_from_slice(&a.clock.errors[j + 1 - HISTORY..=j]);
                    let v = previous[HISTORY - 2];
                    previous[HISTORY - 2] = f32::NAN;
                    let (delete, _) = base(&previous, HISTORY - 1);
                    previous[HISTORY - 2] = v;
                    previous[HISTORY - 1] += 8.;
                    let (spike, _) = base(&previous, HISTORY - 1);
                    writeln!(csv, ",{delete},{spike}")?;
                }
            }
        }
    }
    csv.flush()?;
    lagged.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let folder = Path::new("data/cache/pesquisa/dados/explora_ms");
    let root = Path::new("data/cache/r35");
    let out = root.join("bridge");
    let grid = open::load(
        folder,
        open::START.parse()?,
        open::END.parse()?,
        date_start("2025-02-01".parse()?),
    )?;
    let panel = support::reference(&grid)?;
    let buf = fs::read(root.join("three.bin"))?;
    ensure!(buf.len() == grid.len() * HOURS * 3 * 8);
    let data: Vec<_> = grid
        .iter()
        .enumerate()
        .map(|(i, c)| Archive::from_open(c, i, &panel[i], &buf))
        .collect();
    let rotation = support::rotation(data[0].first);
    let reference = nowcast::fit(&data.iter().map(Archive::train).collect::<Vec<_>>());
    let recorded: serde_json::Value = serde_json::from_slice(&fs::read(root.join("short-fit.json"))?)?;
    let old: Nowcast = serde_json::from_value(recorded["five"].clone())?;
    ensure!(reference == old, "five-summary baseline changed");
    match std::env::args().nth(1).as_deref() {
        Some("fit") => {
            ensure!(
                !out.exists(),
                "use a clean output location, never overwrite earlier fits"
            );
            fs::create_dir(&out)?;
            fit(&data, &out, &rotation)?;
        }
        Some("verify") => scores(&data, &out, &rotation, &reference)?,
        Some(mode) if mode.starts_with("field-") => propagation::run(mode, &data, &reference, root)?,
        _ => anyhow::bail!("expected fit or verify"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn diary() -> Archive {
        Archive {
            first: 0,
            id: 2,
            mean: vec![1.; HOURS],
            sd: vec![1.; HOURS],
            y: vec![2.; HOURS],
            clock: Record {
                errors: vec![1.; HOURS],
                solar: vec![0; HOURS],
            },
        }
    }
    #[test]
    fn truth_after_issue_cannot_change_a_case() {
        let mut a = diary();
        let rolling = support::rotation(date_start("2025-02-01".parse().unwrap()));
        let before = a.frame(OCT, OCT - 1, OCT + 5);
        a.y[OCT..].fill(-1234.);
        let after = a.frame(OCT, OCT - 1, OCT + 5);
        assert_eq!(
            before.recorded().unwrap().geometry(),
            after.recorded().unwrap().geometry()
        );
        assert_eq!(before.target.celsius, after.target.celsius);
        for t in HISTORY..FIT {
            assert!(rolling[t] < FIT);
        }
    }
}
