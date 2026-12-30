//! Compare two independently compiled versions against the same archived,
//! completely artificial fixture. Neither raw nor real-weather inputs accepted.
use probability_flux::{Clock, Input, Model, Outcome, Pilot, Schema, Stamp, Trainer};
use std::{fs, path::Path};
const DIR: &str = "data/cache/r35/h51-demo";
const H: usize = 8760;
const FIT: usize = 232 * 24;
const GAP: usize = 7 * 24;
const FIRST: usize = FIT + GAP;
const ROW: usize = 49;
const NAMES: [&str; 5] = ["full", "static", "magnitude", "old", "residual"];
fn load(file: &str, n: usize) -> Vec<f64> {
    let buf = fs::read(Path::new(DIR).join(file)).unwrap();
    assert_eq!(buf.len(), 8 * n);
    buf.chunks_exact(8)
        .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn pilot(row: &[f64]) -> Pilot {
    Pilot::new(row[21], row[22]).unwrap()
}
fn one<'a>(name: &str, schema: &'a Schema, x: &'a [f64], j: usize, training: bool, v: &'a mut [f64; 26]) -> Input<'a> {
    let n = x.len() / ROW;
    let row = &x[ROW * j..ROW * (j + 1)];
    let city = row[0] as u32;
    let valid = row[1] as i64;
    let ahead = row[2] as i64;
    let issued = valid - ahead * 24;
    assert_eq!(ahead as usize, j % 3 + 1);
    let series = if name == "residual" {
        3 * city + ahead as u32 - 1
    } else {
        city
    };
    let stamp = Stamp {
        series,
        valid,
        issued,
        received: issued,
        clock: Clock::Nominal,
    };
    v.copy_from_slice(&row[23..]);
    if name == "old" {
        let step = 31 * 24 * 3;
        let prior = if training {
            (j + n - step) % n
        } else {
            j.checked_sub(step).unwrap()
        };
        v[3..].copy_from_slice(&x[prior * ROW + 26..(prior + 1) * ROW]);
    }
    Input::new(schema, stamp, pilot(row), &v[..schema.width()]).unwrap()
}
fn train(name: &str, x: &[f64], y: &[f64]) -> Model {
    let previous = fs::read(Path::new(DIR).join(format!("{name}.flux"))).unwrap();
    let check = Model::from_bytes(&previous).unwrap();
    assert!(check.to_bytes() == previous);
    let schema = check.schema().clone();
    assert_eq!(check.trained_before(), x[1] as i64 + FIT as i64 + 24);
    let mut trainer = Trainer::new(schema.clone(), check.trained_before(), Clock::Nominal);
    for city in 0..2 {
        let label = &y[city * FIT * 3..(city + 1) * FIT * 3];
        let data = &x[city * FIT * ROW * 3..(city + 1) * FIT * ROW * 3];
        let n = label.chunks_exact(3).filter(|t| t[2].is_finite()).count();
        let mut lagged = [usize::MAX; FIT];
        if name == "residual" {
            for h in 0..24 {
                let calendar: Vec<_> = (h..FIT).step_by(24).filter(|&i| label[3 * i + 2].is_finite()).collect();
                let mut old = calendar.clone();
                if !old.is_empty() {
                    old.rotate_right(31 % calendar.len());
                }
                for (k, v) in calendar.into_iter().zip(old) {
                    lagged[k] = v;
                }
            }
        }
        for k in 0..3 * FIT {
            let j = if name == "residual" { 3 * (k % FIT) + k / FIT } else { k };
            let t = j / 3;
            let mut y = label[t * 3 + 2];
            if y.is_nan() {
                continue;
            }
            let mut work = [0.; 26];
            let input = one(name, &schema, data, j, true, &mut work);
            let stamp = input.stamp();
            assert_eq!(label[t * 3 + 1] as i64, stamp.valid);
            if name == "residual" {
                let z = lagged[t];
                let p = pilot(&data[ROW * (3 * z + j % 3)..]);
                let q = input.pilot();
                y = q.center() + q.sd() * ((label[3 * z + 2] - p.center()) / p.sd());
            }
            let outcome = Outcome {
                series: stamp.series,
                valid: stamp.valid,
                received: stamp.valid + if city == 0 { 1 } else { 24 },
                value: y,
            };
            trainer.observe(input, outcome, 1. / n as f64).unwrap();
        }
    }
    let (predictor, details) = trainer.fit().unwrap();
    assert_eq!(details.observations, 32937);
    assert!(predictor.to_bytes() == previous, "discrepant model: {name}");
    predictor
}
fn main() {
    let x = load("input-5568-0.bin", 2 * FIT * 3 * ROW);
    let y = load("thermometer-5568.bin", 2 * FIT * 3);
    let bank = NAMES.map(|name| train(name, &x, &y));
    let obs = load("thermometer-8760.bin", 2 * H * 3);
    let (mut count, mut scored, mut different) = (0usize, 0usize, 0usize);
    let mut max = 0f64;
    for lag in 0..2 {
        let x = load(&format!("input-8760-{lag}.bin"), 2 * H * 3 * ROW);
        let total = 2 * (H - FIRST) * 3 * 6;
        let answers = load(&format!("forecast{lag}.bin"), total * 27);
        let scores = load(&format!("scores{lag}.bin"), total * 2);
        let mut z = 0;
        for city in 0..2 {
            let data = &x[city * H * 3 * ROW..(city + 1) * H * 3 * ROW];
            for j in 3 * FIRST..3 * H {
                let y = obs[(city * H + j / 3) * 3 + 2];
                for k in 0..6 {
                    let f = if k == 0 {
                        pilot(&data[j * ROW..]).baseline()
                    } else {
                        let model = &bank[k - 1];
                        let mut work = [0.; 26];
                        model
                            .forecast(one(NAMES[k - 1], model.schema(), data, j, false, &mut work))
                            .unwrap()
                    };
                    let m = f.median();
                    let vals = [
                        m,
                        f.mean(),
                        f.quantile(0.025).unwrap(),
                        f.quantile(0.1).unwrap(),
                        f.quantile(0.9).unwrap(),
                        f.quantile(0.975).unwrap(),
                        f.probability(m - 1., m + 1.).unwrap(),
                    ];
                    for (i, v) in vals.into_iter().chain(f.density_ratios()).enumerate() {
                        let other = answers[z * 27 + i];
                        let delta = (v - other).abs();
                        max = max.max(delta);
                        if v.to_bits() != other.to_bits() {
                            different += 1;
                            assert!(i == 6 && delta < 1e-12, "different field {i} for forecast {z}");
                        }
                    }
                    if y.is_finite() {
                        assert_eq!(scores[2 * z].to_bits(), f.cdf(y).unwrap().to_bits());
                        assert_eq!(scores[2 * z + 1].to_bits(), f.crps(y).unwrap().to_bits());
                        scored += 1;
                    } else {
                        assert!(scores[2 * z].is_nan() && scores[2 * z + 1].is_nan());
                    }
                    count += 1;
                    z += 1;
                }
            }
        }
        assert_eq!(z, total);
    }
    println!(
        "models=5 forecasts={count} fields={} observed={scored} different={different} maximum={max:e}",
        count * 27
    );
}
