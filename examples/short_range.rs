//! L6 and P35. Uses already written 24-hour forecasts as the anchor for intra-day revisions.
mod support;
use anyhow::{ensure, Result};
use rust_weather_ml::{
    clock::date_start,
    data::{CitySeries, CLOUD, DEW, PRESSURE, RADIATION, WIND},
    features::hourly::Hourly,
    models::{
        linear::{at, backward, dot, factor, forward},
        nowcast::Nowcast,
    },
    stations::STATIONS,
    training::{
        nowcast::{fit, Record},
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

const HORIZONS: usize = 6;
const REG: f64 = 150.;
const N: usize = 4;
type Instruments = [f64; N];

fn mixing(speed_ms: f64, cloud_pct: f64, shortwave: f64) -> Option<f64> {
    if !(speed_ms.is_finite() && speed_ms >= 0. && (0.0..=100.).contains(&cloud_pct) && shortwave.is_finite()) {
        return None;
    }
    let calm = 1. / (1. + (speed_ms / 3.).powi(2));
    let dark = 1. / (1. + shortwave.max(0.) / 120.);
    Some(calm * dark * (1. - cloud_pct / 100.))
}

struct Diary {
    city: usize,
    thermal: Record,
    probes: Vec<Instruments>,
    m: Vec<f64>,
    sun: [f64; 24],
    average: f64,
}

impl Diary {
    fn new(city: usize, grid: &CitySeries, anc: &[[f32; 3]], obs: &[[f32; 4]]) -> Self {
        let f = Hourly::new(city, &STATIONS[city], grid);
        let mut sun = [(0., 0usize); 24];
        let mut m = Vec::with_capacity(HOURS);
        let mut probes = Vec::with_capacity(HOURS);
        let mut thermal = Record {
            errors: vec![],
            solar: vec![],
        };
        for t in 0..HOURS {
            let i = OFFSET + t;
            let local = f.sun(i).0 as usize;
            let y = grid.obs[i].temp;
            let p = grid.phys[i][0];
            let ws = f64::from(p[WIND]) / 3.6;
            let z = mixing(ws, f64::from(p[CLOUD]), f64::from(p[RADIATION]));
            if t < FIT {
                if let Some(value) = z {
                    sun[local].0 += value;
                    sun[local].1 += 1;
                }
            }
            m.push(z.unwrap_or(f64::NAN));
            let o = obs[i].map(f64::from);
            probes.push([
                o[0] - f64::from(p[DEW]),
                o[1] - ws,
                o[2] - f64::from(p[PRESSURE]),
                o[3] - f64::from(p[CLOUD]) / 100.,
            ]);
            thermal.errors.push(y - anc[t][0]);
            thermal.solar.push(local);
        }
        assert!(sun.iter().all(|(_, n)| *n > 0));
        let average = sun.iter().map(|(s, _)| s).sum::<f64>() / sun.iter().map(|(_, n)| n).sum::<usize>() as f64;
        Self {
            city,
            thermal,
            probes,
            m,
            average,
            sun: sun.map(|(s, n)| s / n as f64),
        }
    }
    fn train(&self) -> Record {
        Record {
            errors: self.thermal.errors[..FIT].to_vec(),
            solar: self.thermal.solar[..FIT].to_vec(),
        }
    }
    fn probe_norm(&self) -> (Instruments, Instruments) {
        let mean = from_fn(|k| {
            let x = || self.probes[..FIT].iter().map(|v| v[k]).filter(|v| v.is_finite());
            x().sum::<f64>() / (x().count().max(1) as f64)
        });
        let sd = from_fn(|k| {
            let x = || self.probes[..FIT].iter().map(|v| v[k]).filter(|v| v.is_finite());
            (x().map(|v| (v - mean[k]).powi(2)).sum::<f64>() / (x().count().max(1) as f64))
                .sqrt()
                .max(1e-6)
        });
        (mean, sd)
    }
    fn rows(&self, times: std::ops::Range<usize>, base: &Nowcast, other: &[usize], mut use_row: impl FnMut(Row)) {
        let stop = times.end;
        let (mean, sd) = self.probe_norm();
        let z = |j: usize| {
            from_fn(|k| {
                let x = (self.probes[j][k] - mean[k]) / sd[k];
                if x.is_finite() {
                    x.clamp(-5., 5.)
                } else {
                    0.
                }
            })
        };
        for issue in times {
            let report = issue - 1;
            let e = f64::from(self.thermal.errors[report]);
            if !e.is_finite() {
                continue;
            }
            let instruments = [z(report), z(other[report])];
            let mut running = [1.; 3];
            let mut constant = 1.;
            for valid in issue..=(issue + HORIZONS).min(stop - 1) {
                for (acc, m) in
                    running
                        .iter_mut()
                        .zip([self.m[valid], self.m[other[valid]], self.sun[self.thermal.solar[valid]]])
                {
                    *acc *= 0.60 + 0.35 * m;
                }
                constant *= 0.60 + 0.35 * self.average;
                let h = valid - issue;
                if h == 0 {
                    continue;
                }
                let initial = f64::from(self.thermal.errors[valid]);
                if !initial.is_finite() {
                    continue;
                }
                let (shift, _) = base.after(&self.thermal.errors, report, self.thermal.solar[report], h + 1);
                assert!(shift.is_finite());
                let mix = running.map(|v| (v - constant) * e.clamp(-4., 4.));
                let mix = if mix.iter().all(|x| x.is_finite()) {
                    Some(mix)
                } else {
                    None
                };
                use_row(Row {
                    city: self.city,
                    issue,
                    h: h - 1,
                    initial,
                    base: initial - f64::from(shift),
                    instruments,
                    mix,
                });
            }
        }
    }
}

#[derive(Debug)]
struct Row {
    city: usize,
    issue: usize,
    h: usize,
    initial: f64,
    base: f64,
    instruments: [Instruments; 2],
    mix: Option<[f64; 3]>,
}

#[derive(Clone, Copy, Default)]
struct Regression {
    xx: [f64; 10],
    xy: Instruments,
}
impl Regression {
    fn add(&mut self, x: Instruments, y: f64) {
        for i in 0..N {
            self.xy[i] += x[i] * y;
            for j in 0..=i {
                self.xx[at(i, j)] += x[i] * x[j];
            }
        }
    }
    fn solve(mut self) -> Instruments {
        for j in 0..N {
            self.xx[at(j, j)] += REG;
        }
        factor(&mut self.xx, N);
        forward(&self.xx, &mut self.xy);
        backward(&self.xx, &mut self.xy);
        assert!(self.xy.iter().all(|x| x.is_finite()));
        self.xy
    }
}

fn main() -> Result<()> {
    let dir = Path::new("data/cache/pesquisa/dados/explora_ms");
    let out = Path::new("data/cache/r35");
    let start = date_start("2025-02-01".parse()?);
    let cities = open::load(dir, open::START.parse()?, open::END.parse()?, start)?;
    let observed = open::instruments(dir)?;
    let anchors = support::reference(&cities)?;
    let diaries: Vec<_> = cities
        .iter()
        .enumerate()
        .map(|(c, city)| Diary::new(c, city, &anchors[c], &observed[c * city.len()..(c + 1) * city.len()]))
        .collect();
    let training: Vec<_> = diaries.iter().map(Diary::train).collect();
    let base = fit(&training);
    let other = support::rotation(start);
    let mut alpha = [(0., 0.); 3];
    let mut reg = [[Regression::default(); 2]; HORIZONS];
    let mut n = 0usize;
    for d in &diaries {
        d.rows(1..FIT, &base, &other, |r| {
            n += 1;
            if let Some(mix) = r.mix {
                for ((xx, xy), x) in alpha.iter_mut().zip(mix) {
                    *xx += x * x;
                    *xy += x * r.base;
                }
            }
            for (re, x) in reg[r.h].iter_mut().zip(r.instruments) {
                re.add(x, r.base);
            }
        });
    }
    let beta = reg.map(|v| v.map(Regression::solve));
    ensure!(alpha.iter().all(|(xx, _)| *xx > 0.), "insufficient weather variability");
    let k = alpha.map(|(xx, xy)| (xy / xx).clamp(0., 1.));
    let record = serde_json::json!({"n":n,"mixing":k,"sums":alpha,"instruments":beta,"five":base,
        "solar":diaries.iter().map(|d|d.sun).collect::<Vec<_>>(),
        "means":diaries.iter().map(|d|d.average).collect::<Vec<_>>()});
    fs::write(
        out.join("short-fit.json"),
        serde_json::to_string_pretty(&record)? + "\n",
    )?;
    let mut w = BufWriter::new(File::create(out.join("short.part"))?);
    writeln!(w, "city,issue,h,none,five,physical,rotated,solar,extra,placebo")?;
    let mut count = 0;
    for d in &diaries {
        let mut rows = Vec::new();
        d.rows(OCT..HOURS, &base, &other, |r| rows.push(r));
        for r in rows {
            let mix = r.mix.map_or([f64::NAN; 3], |mix| from_fn(|i| r.base - k[i] * mix[i]));
            let extra: [f64; 2] = from_fn(|i| r.base - dot(&beta[r.h][i], &r.instruments[i]));
            writeln!(
                w,
                "{},{},{},{},{},{},{},{},{},{}",
                r.city,
                r.issue - OCT,
                r.h + 1,
                r.initial,
                r.base,
                mix[0],
                mix[1],
                mix[2],
                extra[0],
                extra[1]
            )?;
            count += 1;
        }
    }
    w.flush()?;
    fs::rename(out.join("short.part"), out.join("short.csv"))?;
    println!("{n} training rows, {count} open comparisons. P35 coefficients {k:?}");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_score_stays_bounded_including_edges() {
        assert_eq!(mixing(0., 0., -5.), Some(1.));
        assert_eq!(mixing(0., 100., 120.), Some(0.));
        assert_eq!(mixing(3., 50., 120.), Some(0.125));
        assert!(mixing(f64::NAN, 100., 0.).is_none());
        assert!(mixing(0., 110., 0.).is_none());
    }
    #[test]
    fn more_sun_or_wind_never_increases_the_contraction() {
        for i in 1..100 {
            let v = i as f64;
            assert!(mixing(v, 0., 200.) < mixing(v - 1., 0., 200.));
            assert!(mixing(1., 10., v) < mixing(1., 10., v - 1.));
        }
    }
}
