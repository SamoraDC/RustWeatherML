//! L4. Twelve predictors over the medians of the possible days. All cohorts and rules are fixed.
mod regional_input;
mod weather_days;
use anyhow::{ensure, Result};
use regional_input::*;
use rust_weather_ml::models::linear::{at, backward, dot, factor, forward};
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use weather_days::{bounds, errors, quantiles, sample, scenario, Hours};

const N: usize = 12;
const REG: f64 = 150.;
const JUNE: usize = 120; // February through May, 28 + 31 + 30 + 31
const FIT: usize = 235;
const OCT: usize = 242;
const DAYS: usize = HOURS / 24;
type Pair = [f64; 2];
type Features = [f64; N];

struct Day {
    station: usize,
    date: usize,
    mean: Hours,
    sd: Hours,
    obs: Hours,
    x: Features,
    rotation: Features,
}

fn average(h: &Hours) -> f64 {
    let entries = || h.iter().copied().filter(|v| v.is_finite());
    entries().sum::<f64>() / entries().count() as f64
}
fn design(m: &Hours, s: &Hours, context: [f64; 4]) -> Features {
    let mut x = [f64::NAN; N];
    x[8..].copy_from_slice(&context);
    if !m.iter().all(|q| q.is_finite()) || !s.iter().all(|v| *v > 0. && v.is_finite()) {
        return x;
    }
    let [a, b] = bounds(m);
    let at_value = |v| s[m.iter().position(|q| *q == v).unwrap()];
    x[..8].copy_from_slice(&[
        average(m),
        b - a,
        b,
        a,
        average(s),
        bounds(s)[1],
        at_value(b),
        at_value(a),
    ]);
    x
}
impl Day {
    fn complete(&self) -> bool {
        self.obs.iter().all(|v| v.is_finite()) && self.x[0].is_finite()
    }
    fn medians(&self, archive: &[&Hours]) -> Pair {
        let mut sides = [Vec::with_capacity(archive.len()), Vec::with_capacity(archive.len())];
        for error in archive {
            let limits = bounds(&scenario(&self.mean, &self.sd, error));
            for k in 0..2 {
                sides[k].push((limits[k], 1.));
            }
        }
        sides.map(|p| quantiles(p)[1])
    }
}

fn rotate(t: usize) -> usize {
    let calendar = [0, 28, 59, 89, JUNE, 150, 181, 212, FIT, OCT, 273, 303, 334, DAYS];
    let win = calendar.windows(2).find(|w| w[0] <= t && t < w[1]).unwrap();
    win[0] + (t - win[0] + 13) % (win[1] - win[0])
}
fn collect(meta: &Meta, k: usize, train: bool) -> Result<Vec<Day>> {
    let mut raw = File::open(Path::new(DIR).join("hours.f32"))?;
    let mut pred = File::open(Path::new(DIR).join(format!("region-{k}.f32")))?;
    ensure!(pred.metadata()?.len() == (STATIONS * HOURS * 2 * 4) as u64);
    let mut out = Vec::new();
    let context = ["std", "ws", "cloud", "rad"].map(|name| 2 + meta.inputs.iter().position(|v| v == name).unwrap());
    let cohort = if train {
        &meta.splits[k].train
    } else {
        &meta.splits[k].test
    };
    for &i in cohort {
        let a = floats(&mut raw, (i * T + FIRST) * SIZE, HOURS * SIZE)?;
        let estimates = floats(&mut pred, i * HOURS * 2, HOURS * 2)?;
        let daily = |t: usize| {
            let data = |field: usize| from_fn(|h| f64::from(a[(t * 24 + h) * SIZE + field]));
            let mean = from_fn(|h| f64::from(estimates[(t * 24 + h) * 2]));
            let sd = from_fn(|h| f64::from(estimates[(t * 24 + h) * 2 + 1]));
            let x = design(&mean, &sd, context.map(|q| average(&data(q))));
            (mean, sd, x)
        };
        for t in if train { 0..FIT } else { OCT..DAYS } {
            let (mean, sd, x) = daily(t);
            let obs = from_fn(|h| f64::from(a[(t * 24 + h) * SIZE]));
            let d = Day {
                station: i,
                date: t,
                mean,
                sd,
                obs,
                x,
                rotation: daily(rotate(t)).2,
            };
            if d.complete() {
                out.push(d);
            }
        }
    }
    Ok(out)
}

struct Row {
    x: [Features; 2],
    anchor: Pair,
    actual: Pair,
    station: usize,
    date: usize,
}
impl Row {
    fn new(day: &Day, archive: &[&Hours]) -> Self {
        Self {
            x: [day.x, day.rotation],
            anchor: day.medians(archive),
            actual: bounds(&day.obs),
            station: day.station,
            date: day.date,
        }
    }
    fn error(&self, k: usize) -> f64 {
        self.actual[k] - self.anchor[k]
    }
}

#[derive(serde::Serialize)]
struct Ridge {
    mean: Features,
    sd: Features,
    shift: Pair,
    weight: [Features; 2],
    arm: usize,
}
impl Ridge {
    fn scale(&self, x: &Features) -> Features {
        from_fn(|i| {
            if x[i].is_finite() {
                (x[i] - self.mean[i]) / self.sd[i]
            } else {
                0.
            }
        })
    }
    fn fit(rows: &[Row], arm: usize) -> Self {
        assert!(!rows.is_empty() && rows.iter().all(|r| (JUNE..FIT).contains(&r.date)));
        let mut model = Self {
            mean: [0.; N],
            sd: [1.; N],
            shift: [0.; 2],
            weight: [[0.; N]; 2],
            arm,
        };
        for i in 0..N {
            let valid = || rows.iter().map(|r| r.x[arm][i]).filter(|v| v.is_finite());
            let n = valid().count() as f64;
            assert!(n > 1.);
            let mu = valid().sum::<f64>() / n;
            model.mean[i] = mu;
            let sd = (valid().map(|x| (x - mu).powi(2)).sum::<f64>() / n).sqrt();
            if sd > 0. {
                model.sd[i] = sd;
            }
        }
        model.shift = from_fn(|k| rows.iter().map(|r| r.error(k)).sum::<f64>() / rows.len() as f64);
        let mut gram = vec![0.; at(N, 0)];
        for r in rows {
            let z = model.scale(&r.x[arm]);
            for i in 0..N {
                for j in 0..=i {
                    gram[at(i, j)] += z[i] * z[j];
                }
                for k in 0..2 {
                    model.weight[k][i] += z[i] * (r.error(k) - model.shift[k]);
                }
            }
        }
        for i in 0..N {
            gram[at(i, i)] += REG;
        }
        factor(&mut gram, N);
        for w in &mut model.weight {
            forward(&gram, w);
            backward(&gram, w);
        }
        assert!(model.weight.iter().flatten().all(|v| v.is_finite()));
        model
    }
    fn forecast(&self, r: &Row) -> Pair {
        let z = self.scale(&r.x[self.arm]);
        from_fn(|k| r.anchor[k] + self.shift[k] + dot(&z, &self.weight[k]))
    }
}
fn main() -> Result<()> {
    let dir = Path::new(DIR);
    let meta = metadata()?;
    let original = fs::read(dir.join("restore.json"))?;
    ensure!(original == fs::read(dir.join("complete.json"))?);
    let restored: serde_json::Value = serde_json::from_slice(&original)?;
    ensure!(restored["failures"] == 0);
    let mut out = BufWriter::new(File::create(dir.join("daily.csv"))?);
    writeln!(
        out,
        "fold,station,day,lo,hi,base_lo,base_hi,fit_lo,fit_hi,perm_lo,perm_hi,offset_lo,offset_hi"
    )?;
    for k in 0..5 {
        let fit = collect(&meta, k, true)?;
        let source: Vec<_> = fit
            .iter()
            .filter(|d| d.date < JUNE)
            .map(|d| errors(&d.obs, &d.mean, &d.sd))
            .collect();
        ensure!(source.len() >= 200);
        let archive = sample(&source, 200);
        let rows: Vec<_> = fit
            .iter()
            .filter(|d| d.date >= JUNE)
            .map(|d| Row::new(d, &archive))
            .collect();
        let models = [0, 1].map(|a| Ridge::fit(&rows, a));
        fs::write(dir.join(format!("ridge-{k}.json")), serde_json::to_vec_pretty(&models)?)?;
        drop(fit);
        let test = collect(&meta, k, false)?;
        eprintln!(
            "fold {k}: {} source, {} training, {} test days",
            source.len(),
            rows.len(),
            test.len()
        );
        for day in test {
            let r = Row::new(&day, &archive);
            let constant = from_fn(|i| r.anchor[i] + models[0].shift[i]);
            write!(out, "{k},{},{}", r.station, r.date)?;
            for pair in [
                r.actual,
                r.anchor,
                models[0].forecast(&r),
                models[1].forecast(&r),
                constant,
            ] {
                for x in pair {
                    ensure!(x.is_finite());
                    write!(out, ",{x}")?;
                }
            }
            writeln!(out)?;
        }
    }
    out.flush()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_crossing_the_month_or_embargo() {
        for t in 0..DAYS {
            for boundary in [JUNE, 150, 181, 212, FIT, OCT, 273, 303, 334, DAYS] {
                assert_eq!(t < boundary, rotate(t) < boundary);
            }
        }
    }
    #[test]
    fn optima_use_first_extremum() {
        let mut m = [3.; 24];
        m[3] = 5.;
        m[4] = 5.;
        let mut s = [1.; 24];
        s[3] = 2.;
        s[4] = 4.;
        let x = design(&m, &s, [0.; 4]);
        assert_eq!([x[1], x[5], x[6], x[7]], [2., 4., 2., 1.]);
    }
    #[test]
    fn intercept_alone_recovers_constant_error() {
        let r = || Row {
            x: [[1.; N]; 2],
            anchor: [10., 20.],
            actual: [11., 19.],
            station: 0,
            date: JUNE,
        };
        let fit = Ridge::fit(&[r(), r(), r()], 0);
        assert_eq!(fit.forecast(&r()), r().actual);
    }
}
