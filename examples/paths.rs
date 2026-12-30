//! L5. Keep actual sequential daily errors intact, varying only the probability of each day.
mod support;
mod weather_days;

use anyhow::{ensure, Result};
use chrono::{Datelike, NaiveDate, Timelike};
use rust_weather_ml::{
    clock::{date_start, to_local},
    data::{CitySeries, CLOUD, RADIATION, WIND},
    stations::STATIONS,
    training::open,
};
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use support::{FIT, HOURS, OCT, OFFSET};
use weather_days::{bounds, errors, quantiles, sample, scenario, Hours};

const K: usize = 5;
type Features = [f64; K];

#[derive(Clone)]
struct Day {
    id: usize,
    date: NaiveDate,
    start: usize,
    mean: Hours,
    scale: Hours,
    obs: Hours,
    weather: Features,
    other: Features,
}

impl Day {
    fn known(&self) -> bool {
        self.obs.iter().all(|x| x.is_finite())
    }
    fn archive(&self) -> (Hours, Features, Features) {
        (errors(&self.obs, &self.mean, &self.scale), self.weather, self.other)
    }
}
fn mean(v: Hours) -> f64 {
    let valid = || v.iter().copied().filter(|x| x.is_finite());
    valid().sum::<f64>() / valid().count() as f64
}
fn pool(cities: &[CitySeries], anchors: &[Vec<[f32; 3]>], buf: &[u8], lead: usize) -> (Vec<Day>, Vec<Day>) {
    let mut fit = vec![];
    let mut test = vec![];
    for (id, (c, anchor)) in cities.iter().zip(anchors).enumerate() {
        let tz = STATIONS[id].tz;
        let local = |t| to_local(c.hour(OFFSET + t), tz);
        let mut local_days = Vec::new();
        for t in 0..=HOURS - 24 {
            let start = local(t);
            if start.hour() != 0 || local(t + 24).hour() != 0 {
                continue;
            }
            let date = start.date_naive();
            if t + 24 > FIT && (t < OCT || date < NaiveDate::from_ymd_opt(2025, 10, 1).unwrap()) {
                continue;
            }
            let q = from_fn(|h| f64::from(anchor[t + h][lead]));
            let scale = from_fn(|h| {
                let at = ((id * HOURS + t + h) * 3 + lead) * 8 + 4;
                f64::from(f32::from_le_bytes(buf[at..at + 4].try_into().unwrap()))
            });
            assert!(scale.iter().all(|x| *x > 0. && x.is_finite()));
            let obs = from_fn(|h| f64::from(c.obs[OFFSET + t + h].temp));
            let field = |k: usize| mean(from_fn(|h| f64::from(c.phys[OFFSET + t + h][lead][k])));
            let [lo, hi] = bounds(&q);
            let weather = [mean(q), hi - lo, field(WIND) / 3.6, field(CLOUD), field(RADIATION)];
            local_days.push(Day {
                id,
                date,
                start: t,
                mean: q,
                scale,
                obs,
                weather,
                other: [0.; K],
            });
        }
        let mut begin = 0;
        while begin < local_days.len() {
            let key = |d: &Day| (d.date.year(), d.date.month(), d.start < OCT);
            let mut end = begin + 1;
            while end < local_days.len() && key(&local_days[end]) == key(&local_days[begin]) {
                end += 1;
            }
            for i in begin..end {
                local_days[i].other = local_days[begin + (i - begin + 13) % (end - begin)].weather;
            }
            begin = end;
        }
        for day in local_days {
            if day.start + 24 <= FIT {
                fit.push(day);
            } else {
                test.push(day);
            }
        }
    }
    // Standardize on all forecast dates in the fitting window. Missing coordinates get the training mean.
    for k in 0..K {
        let present = || fit.iter().map(|d| d.weather[k]).filter(|x| x.is_finite());
        let n = present().count() as f64;
        let mu = present().sum::<f64>() / n;
        let sd = (present().map(|v| (v - mu).powi(2)).sum::<f64>() / n).sqrt();
        assert!(sd > 0. && sd.is_finite());
        for d in fit.iter_mut().chain(&mut test) {
            for v in [&mut d.weather[k], &mut d.other[k]] {
                *v = if v.is_finite() { (*v - mu) / sd } else { 0. };
            }
        }
    }
    (fit, test)
}

fn events(t: &Hours) -> [bool; 3] {
    let [lo, hi] = bounds(t);
    [hi >= 30., lo < 10., t.windows(4).any(|w| w[0] - w[3] >= 3.)]
}
fn resemblance(a: Features, b: Features) -> f64 {
    let d = a.into_iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    (-0.5 * d / K as f64).exp()
}
fn predict(day: &Day, archive: &[&(Hours, Features, Features)], arm: usize) -> [f64; 9] {
    let mut extremes = [vec![], vec![]];
    let mut p = [0.; 3];
    let mut total = 0.;
    for (e, x, control) in archive.iter().copied() {
        let w = match arm {
            1 => resemblance(day.weather, *x),
            2 => resemblance(day.other, *control),
            _ => 1.,
        };
        let path = scenario(&day.mean, &day.scale, e);
        for (data, x) in extremes.iter_mut().zip(bounds(&path)) {
            data.push((x, w));
        }
        for (q, yes) in p.iter_mut().zip(events(&path)) {
            if yes {
                *q += w;
            }
        }
        total += w;
    }
    let [low, high] = extremes.map(quantiles);
    let [a, b, c] = p.map(|x| x / total);
    [low[0], low[1], low[2], high[0], high[1], high[2], a, b, c]
}

fn main() -> Result<()> {
    let dir = Path::new("data/cache/pesquisa/dados/explora_ms");
    let out = Path::new("data/cache/r35");
    let cities = open::load(
        dir,
        open::START.parse()?,
        open::END.parse()?,
        date_start("2025-02-01".parse()?),
    )?;
    let anchor = support::reference(&cities)?;
    let buf = fs::read(out.join("three.bin"))?;
    ensure!(buf.len() == cities.len() * HOURS * 3 * 8);
    let mut f = BufWriter::new(File::create(out.join("paths.csv"))?);
    writeln!(
        f,
        "city,local_date,start,lead,arm,min10,min50,min90,max10,max50,max90,hot,cold,drop"
    )?;
    for l in 0..3 {
        let (fit, test) = pool(&cities, &anchor, &buf, l);
        let archive: Vec<_> = fit.iter().filter(|d| d.known()).map(Day::archive).collect();
        ensure!(archive.len() >= 200);
        let all = sample(&archive, 200);
        let thin = sample(&archive, 150);
        eprintln!(
            "lead {}: {} / {} complete fitting days, {} / {} complete test days",
            l + 1,
            archive.len(),
            fit.len(),
            test.iter().filter(|d| d.known()).count(),
            test.len()
        );
        // Write predictions even when truth is missing. The external verifier checks eligibility.
        for d in &test {
            for a in 0..4 {
                let z = predict(d, if a == 3 { &thin } else { &all }, a);
                write!(f, "{},{},{},{},{a}", d.id, d.date, d.start, l + 1)?;
                for v in z {
                    write!(f, ",{v}")?;
                }
                writeln!(f)?;
            }
        }
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn event_boundaries_and_joint_identification() {
        let mut t = [10.; 24];
        t[0] = 30.;
        t[1..4].fill(27.);
        t[4..].fill(26.);
        assert_eq!(events(&t), [true, false, true]);
        assert_eq!(events(&[19.; 24]), events(&[21.; 24]));
    }
    #[test]
    fn uniform_weather_gives_the_reference() {
        let d = Day {
            id: 0,
            date: NaiveDate::from_ymd_opt(2025, 10, 10).unwrap(),
            start: 0,
            mean: [15.; 24],
            obs: [15.; 24],
            scale: [1.; 24],
            weather: [0.; K],
            other: [3.; K],
        };
        let rows = [([1.; 24], [0.; K], [3.; K]), ([-1.; 24], [0.; K], [3.; K])];
        let points = sample(&rows, 2);
        assert_eq!(predict(&d, &points, 0), predict(&d, &points, 1));
        assert_eq!(predict(&d, &points, 0), predict(&d, &points, 2));
    }
}
