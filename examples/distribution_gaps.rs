//! Bound the mean paired CRPS difference at a common, unavailable reading.
//! No label enters this executable. The challenger is reconstructed from
//! the frozen weights and checked against every bit of its exported law.
use anyhow::{ensure, Context, Result};
use probability_flux::{Clock, Forecast, Input, Model, Pilot, Stamp};
use rust_weather_ml::{clock::date_start, models::numeric::normal, training::outputs};
use serde::Serialize;
use std::{env, fs, path::Path};

const LEADS: usize = 3;
const DATA: usize = 4 + 4 + 26 + 27;
const WIDTH: usize = DATA * 8;
const TOL: f64 = 0.00001;
// This is a real-arithmetic bound with a small numerical guard, not a
// proof of floating-point rounding. Independent re-evaluation is required.
const PAD: f64 = 1e-10;

struct Pair {
    center: f64,
    sd: f64,
    f: Forecast,
}
#[derive(Clone, Copy, Debug, Serialize)]
struct Point {
    t: f64,
    d: f64,
    a: f64,
    b: f64,
}
#[derive(Debug, Serialize)]
struct Bound {
    city: usize,
    hour: usize,
    left: Point,
    right: Point,
    min: Point,
    max: Point,
    low: f64,
    high: f64,
    tail: f64,
    evals: usize,
}

fn at(v: &[Pair], t: f64) -> Result<Point> {
    let (mut d, mut a, mut b) = (0., 0., 0.);
    for p in v {
        let diff = t - p.center;
        let (phi, cdf) = normal(diff / p.sd);
        let g = diff * (2. * cdf - 1.) + p.sd * (2. * phi - 1. / std::f64::consts::PI.sqrt());
        ensure!(g >= 0. && (0.0..=1.).contains(&cdf));
        d += g - p.f.crps(t)?;
        a += cdf;
        b += p.f.cdf(t)?;
    }
    let n = v.len() as f64;
    ensure!(d.is_finite());
    Ok(Point {
        t,
        d: d / n,
        a: a / n,
        b: b / n,
    })
}

fn enclose(city: usize, hour: usize, pairs: &[Pair]) -> Result<Bound> {
    ensure!(pairs.len() == LEADS);
    let mut l = f64::INFINITY;
    let mut r = f64::NEG_INFINITY;
    let mut tail = 0.;
    for p in pairs {
        let q = p.f.pilot();
        l = l.min(p.center - 16. * p.sd).min(q.center() - 16. * q.sd());
        r = r.max(p.center + 16. * p.sd).max(q.center() + 16. * q.sd());
        tail += p.sd * normal(16.).0 + 1.9 * q.scale() * (-16. * q.sd() / q.scale()).exp();
    }
    tail *= 2. / pairs.len() as f64;
    ensure!(l < r && tail + PAD < TOL);
    let left = at(pairs, l)?;
    let right = at(pairs, r)?;
    let mut min = if left.d < right.d { left } else { right };
    let mut max = if left.d > right.d { left } else { right };
    let mut low = min.d - tail - PAD;
    let mut high = max.d + tail + PAD;
    let mut stack = vec![(left, right)];
    let mut evals = 2;
    while let Some((u, v)) = stack.pop() {
        ensure!(u.a <= v.a + PAD && u.b <= v.b + PAD);
        let m = 2. * (u.a - v.b) - PAD;
        let big = 2. * (v.a - u.b) + PAD;
        ensure!(m <= big);
        let width = v.t - u.t;
        ensure!(width > 0. && v.d - u.d >= m * width - PAD && v.d - u.d <= big * width + PAD);
        let slack = if m >= 0. || big <= 0. {
            0.
        } else {
            width * (big - m) * 0.25
        };
        let a = u.d.min(v.d) - slack - PAD;
        let b = u.d.max(v.d) + slack + PAD;
        if a >= min.d - TOL && b <= max.d + TOL {
            low = low.min(a);
            high = high.max(b);
        } else {
            let w = at(pairs, (u.t + v.t) / 2.)?;
            evals += 1;
            ensure!(u.t < w.t && w.t < v.t && evals <= 1_000_000, "unresolved interval");
            if w.d < min.d {
                min = w;
            }
            if w.d > max.d {
                max = w;
            }
            stack.push((w, v));
            stack.push((u, w));
        }
    }
    ensure!(low <= min.d && max.d <= high && min.d - low <= TOL + 1e-14 && high - max.d <= TOL + 1e-14);
    Ok(Bound {
        city,
        hour,
        left,
        right,
        min,
        max,
        low,
        high,
        tail,
        evals,
    })
}

fn read(b: &[u8]) -> [f64; DATA] {
    std::array::from_fn(|i| f64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().expect("one scalar")))
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 1, "distribution_gaps simulated|separated");
    let (dir, n, count) = match args[0].as_str() {
        "simulated" => ("data/cache/r35/h51-demo", 2, 252),
        "separated" => ("data/cache/r48/h51", 14, 679),
        _ => anyhow::bail!("mode"),
    };
    let root = Path::new(dir);
    let model = Model::from_bytes(&fs::read(root.join("full.flux"))?)?;
    ensure!(model.clock() == Clock::Nominal && model.schema().width() == 26);
    let data = fs::read(root.join("gap-input.bin"))?;
    ensure!(data.len() == count * LEADS * WIDTH);
    let start = date_start("2025-09-28".parse()?);
    let mut answers = Vec::with_capacity(count);
    let mut prev = None;
    for chunk in data.chunks_exact(LEADS * WIDTH) {
        let key = read(chunk);
        let city = key[0] as usize;
        let hour = key[1] as usize;
        ensure!(city < n && hour < 126 * 24 && prev.is_none_or(|t| t < (city, hour)));
        prev = Some((city, hour));
        let mut pairs = Vec::with_capacity(LEADS);
        for (lead, row) in chunk.chunks_exact(WIDTH).enumerate() {
            let r = read(row);
            let valid = start + hour as i64;
            ensure!(r.iter().all(|z| z.is_finite()));
            ensure!(r[..4] == [city as f64, hour as f64, (lead + 1) as f64, valid as f64]);
            let issued = valid - 24 * (lead as i64 + 1);
            let p = Pilot::new(r[6], r[7])?;
            let stamp = Stamp {
                series: city as u32,
                issued,
                received: issued,
                valid,
                clock: Clock::Nominal,
            };
            let x = Input::new(model.schema(), stamp, p, &r[8..34])?;
            let f = model.forecast(x)?;
            let m = f.median();
            let out = [
                m,
                f.mean(),
                f.quantile(0.025)?,
                f.quantile(0.1)?,
                f.quantile(0.9)?,
                f.quantile(0.975)?,
                f.probability(m - 1., m + 1.)?,
            ];
            for (i, v) in out.into_iter().chain(f.density_ratios()).enumerate() {
                ensure!(
                    v.to_bits() == r[i + 34].to_bits(),
                    "changed law {city} {hour} {lead} {i}"
                );
            }
            ensure!(r[5] > 0.);
            pairs.push(Pair {
                center: r[4],
                sd: r[5],
                f,
            });
        }
        answers.push(enclose(city, hour, &pairs).with_context(|| format!("site {city} hour {hour}"))?);
    }
    outputs::write_once(&root.join("gap-bounds.json"), &serde_json::to_vec(&answers)?)?;
    println!(
        "{} shared readings, {} evaluations, largest number of evaluations {}",
        answers.len(),
        answers.iter().map(|r| r.evals).sum::<usize>(),
        answers.iter().map(|r| r.evals).max().unwrap_or(0)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dense_samples_and_far_tails_are_included() {
        let pairs = [(2., 1., -1., 1.8), (-1., 0.8, 1., 0.5), (0., 2., 0., 0.2)].map(|(center, sd, m, s)| Pair {
            center,
            sd,
            f: Pilot::new(m, s).unwrap().baseline(),
        });
        let b = enclose(0, 0, &pairs).unwrap();
        assert!(b.high - b.low > 0.1);
        for t in (-400..401).map(|n| f64::from(n) / 20.).chain([-100., 100.]) {
            let value = at(&pairs, t).unwrap().d;
            assert!(value >= b.low - 1e-9 && value <= b.high + 1e-9);
        }
    }
}
