//! L2 and pruning. Compares fixed rules on the same open forecast hours.
//! No reading from a production bundle or network access.
mod support;
use anyhow::{ensure, Result};
use rust_weather_ml::{
    clock::date_start,
    data::{CitySeries, CLOUD, DEW, LEADS, PRESSURE, RADIATION, WIND, WIND_DIR},
    features::raw::Raw,
    models::{
        logbook::{Likeness, Logbook, DAYS, TWINS},
        master::Scales,
    },
    stations::STATIONS,
    training::{
        open,
        rehearsal::{likeness, TRUST},
        school::Pool,
    },
};
use std::{
    array::from_fn,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use support::{FIT, HOURS, OCT, OFFSET};

const K: usize = 8;
type Place = [f64; K];
type Leads<T> = [T; LEADS];

fn place(city: &CitySeries, i: usize, l: usize) -> Place {
    let b = city.temp[i][l].map(f64::from);
    let temps = || b.into_iter().filter(|x| x.is_finite());
    let n = temps().count() as f64;
    let mean = temps().sum::<f64>() / n;
    let sd = (temps().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    let p = city.phys[i][l].map(f64::from);
    let theta = p[WIND_DIR].to_radians();
    let w = p[WIND] / 3.6;
    [
        mean,
        sd,
        p[DEW],
        -w * theta.sin(),
        -w * theta.cos(),
        p[RADIATION],
        p[CLOUD],
        p[PRESSURE],
    ]
}

struct Diary {
    loc: Vec<Leads<Place>>,
    err: Vec<Leads<f64>>,
    inv: Leads<Leads<Place>>,
}

impl Diary {
    fn new(city: &CitySeries, anchor: &[Leads<f32>]) -> Self {
        let err = anchor
            .iter()
            .enumerate()
            .map(|(t, p)| p.map(|x| f64::from(city.obs[t + OFFSET].temp) - f64::from(x)))
            .collect();
        let mut loc: Vec<_> = (0..HOURS).map(|t| from_fn(|l| place(city, t + OFFSET, l))).collect();
        for k in 0..K {
            let train = || loc[..FIT].iter().flatten().map(|p| p[k]).filter(|x| x.is_finite());
            let n = train().count() as f64;
            assert!(n > 1.);
            let m = train().sum::<f64>() / n;
            let var = train().map(|x| (x - m).powi(2)).sum::<f64>() / n;
            assert!(var > 0.);
            for p in loc.iter_mut().flatten() {
                p[k] = if p[k].is_finite() { (p[k] - m) / var.sqrt() } else { 0. };
            }
        }
        let inv = from_fn(|l| {
            from_fn(|j| {
                from_fn(|k| {
                    let disagreement = loc[..FIT]
                        .iter()
                        .map(|hours| (hours[l][k] - hours[j][k]).powi(2))
                        .sum::<f64>()
                        / FIT as f64;
                    1. / (1. + disagreement)
                })
            })
        });
        Self { loc, err, inv }
    }

    // lead l is zero-indexed. The observation at issue is excluded, even for the newest younger forecast.
    fn signal(&self, t: usize, l: usize, weather: &[usize]) -> f64 {
        let ask = self.loc[weather[t]][l];
        let mut pairs = Vec::with_capacity(l * DAYS);
        for age in l + 2..=DAYS.min(t / 24) {
            let u = t - 24 * age;
            for j in 0..l {
                let e = self.err[u][j];
                if !e.is_finite() {
                    continue;
                }
                let then = self.loc[weather[u]][j];
                let distance = (0..K)
                    .map(|k| (ask[k] - then[k]).powi(2) * self.inv[l][j][k])
                    .sum::<f64>();
                let kernel = (-0.5 * distance - std::f64::consts::LN_2 * age as f64 / 51.6).exp();
                pairs.push((kernel, e));
            }
        }
        // Keep ties in calendar order. Never break them in favour of lower errors.
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        pairs.truncate(TWINS);
        let weight = pairs.iter().map(|p| p.0).sum::<f64>();
        if weight > 0. {
            pairs.iter().map(|p| p.0 * p.1).sum::<f64>() / weight
        } else {
            0.
        }
    }
}

fn ages(cities: &[CitySeries], anchor: &[Vec<Leads<f32>>], out: &Path) -> Result<()> {
    let train: Vec<_> = cities.iter().zip(anchor).map(|(city, p)| Diary::new(city, p)).collect();
    let maps = [
        (0..HOURS).collect::<Vec<_>>(),
        support::rotation(cities[0].hour(OFFSET)),
    ];
    let mut f = BufWriter::new(File::create(out.join("ages.csv"))?);
    writeln!(f, "city,t,lead,e,estimate,placebo")?;
    let mut slopes = [[0.; 2]; LEADS];
    for l in 1..LEADS {
        for (m, map) in maps.iter().enumerate() {
            let (mut xy, mut xx) = (0., 0.);
            for c in &train {
                for t in 0..FIT {
                    let e = c.err[t][l];
                    if e.is_finite() {
                        let x = c.signal(t, l, map);
                        xy += x * e;
                        xx += x * x;
                    }
                }
            }
            ensure!(xx > 0.);
            slopes[l][m] = xy / xx;
        }
        for (i, c) in train.iter().enumerate() {
            for t in OCT..HOURS {
                let e = c.err[t][l];
                if !e.is_finite() {
                    continue;
                }
                let [a, b] = from_fn(|m| slopes[l][m] * c.signal(t, l, &maps[m]));
                writeln!(f, "{i},{},{},{e},{a},{b}", t - OCT, l + 1)?;
            }
        }
        eprintln!("lead {}, slopes {:?}", l + 1, slopes[l]);
    }
    f.flush()?;
    fs::write(out.join("ages-fit.json"), serde_json::to_vec_pretty(&slopes)?)?;
    Ok(())
}

fn scales() -> Result<Scales> {
    let pool = Pool::load(Path::new("data/cache/pool.bin"))?;
    pool.check_open()?;
    Ok(pool.scales)
}

fn prune(cities: &[CitySeries], out: &Path) -> Result<()> {
    let scales = scales()?;
    let mut thin = likeness();
    for w in &mut thin.weight {
        if *w < 0.40 {
            *w = 0.;
        }
    }
    let models: [Likeness; 2] = [likeness(), thin];
    let dims = models.each_ref().map(|m| m.weight.iter().filter(|w| **w > 0.).count());
    ensure!(dims == [19, 9], "unknown version {dims:?}");
    let buf = fs::read(out.join("three.bin"))?;
    ensure!(buf.len() == cities.len() * HOURS * LEADS * 8);
    let mut f = BufWriter::new(File::create(out.join("prune.csv"))?);
    writeln!(f, "city,t,lead,e,full,thin,delayed,delayed_thin")?;
    for (id, c) in cities.iter().enumerate() {
        let raw = Raw::new(&STATIONS[id], c, None);
        let mut books = models.each_ref().map(|m| Logbook::new(m, 0));
        for l in 0..LEADS {
            let lookup = |t: usize| {
                let idx = ((id * HOURS + t) * LEADS + l) * 8;
                let value = |k| f32::from_le_bytes(buf[k..k + 4].try_into().unwrap());
                (c.obs[OFFSET + t].temp - value(idx), value(idx + 4))
            };
            let places: Vec<_> = (0..HOURS)
                .map(|t| {
                    let x = scales.apply(&raw.row(OFFSET + t, l)?);
                    Some(models.each_ref().map(|m| m.place(&x)))
                })
                .collect();
            let back = (l + 1) * 24;
            for t in back..HOURS {
                let u = t - back;
                let (e, s) = lookup(t);
                let query = places[t].as_ref().filter(|_| t >= OCT && e.is_finite());
                let shift =
                    |k: usize, book: &Logbook| query.map(|p| TRUST[l] * s * book.shift(&models[k], t as i64, l, &p[k]));
                // Before today's report, then after it, with the same frozen underlying networks.
                let delayed: [_; 2] = from_fn(|k| shift(k, &books[k]));
                if let Some(p) = &places[u] {
                    let (error, sd) = lookup(u);
                    ensure!(sd.is_finite() && sd > 0.);
                    for k in 0..2 {
                        books[k].write(u as i64, l, &p[k], error / sd, f32::NAN);
                    }
                }
                if let [Some(a), Some(b)] = delayed {
                    let [full, thin] = from_fn(|k| shift(k, &books[k]).unwrap());
                    writeln!(f, "{id},{},{},{e},{full},{thin},{a},{b}", t - OCT, l + 1)?;
                }
            }
        }
        eprintln!("pruning sensitivity {}/{}", id + 1, cities.len());
    }
    f.flush()?;
    Ok(())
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
    match std::env::args().nth(1).as_deref() {
        Some("ages") => ages(&cities, &support::reference(&cities)?, out),
        Some("prune") => prune(&cities, out),
        _ => anyhow::bail!("expected ages or prune"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_excludes_observation_at_issue_and_after() {
        let mut d = Diary {
            loc: vec![[[0.; K]; 3]; 160],
            err: vec![[f64::NAN; 3]; 160],
            inv: [[[1.; K]; 3]; 3],
        };
        let times: Vec<_> = (0..160).collect();
        for l in 1..3 {
            d.err.fill([f64::NAN; 3]);
            let boundary = 144 - (l + 1) * 24;
            d.err[boundary..].fill([150.; 3]);
            assert_eq!(d.signal(144, l, &times), 0.);
            d.err[boundary - 24] = [2.; 3];
            d.err[boundary - 24][l] = 200.;
            assert!((d.signal(144, l, &times) - 2.).abs() < 1e-12);
        }
    }
    #[test]
    fn control_preserves_hour_and_split() {
        let map = support::rotation(date_start("2025-02-01".parse().unwrap()));
        for (t, &u) in map.iter().enumerate() {
            assert_eq!(t % 24, u % 24);
            assert_eq!(t < FIT, u < FIT);
            assert_eq!(t < OCT, u < OCT);
        }
    }
}
