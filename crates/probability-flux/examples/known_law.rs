//! Known conditional law, protocol 51c. No weather files or live models.
//! Pipe stdout to the independent integration check. Timings go to stderr.
use probability_flux::{Clock, Input, Model, Outcome, Pilot, Schema, Stamp, Trainer, CELLS};
use std::{
    error::Error,
    f64::consts::PI,
    io::{self, Write},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: usize = 26;
const FIT_SEED: u64 = 29_122_026;
const CHECK_SEED: u64 = 51_028_375;
const NUM: usize = 1024;
const LOG_TWO: f64 = std::f64::consts::LN_2;

struct Stream(u64);
impl Stream {
    // Fixed synthetic uniforms strictly inside (0,1). No dependency, no seed selection.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let bits = (z ^ (z >> 31)) >> 12;
        (bits as f64 + 0.5) / (1u64 << 52) as f64
    }
    fn row(&mut self, i: usize) -> [f64; WIDTH] {
        let mut x = [1.; WIDTH];
        x[1] = if i.is_multiple_of(2) { 1. } else { -1. };
        for q in x.iter_mut().skip(2) {
            *q = 2. * self.uniform() - 1.;
        }
        x
    }
}

fn inverse(p: f64, z: f64) -> f64 {
    let u = if 2. * p <= 1. + z {
        p / (1. + z)
    } else {
        1. - (1. - p) / (1. - z)
    };
    u.ln() - (-u).ln_1p()
}
fn law(u: f64, z: f64) -> f64 {
    u + z * u.min(1. - u)
}
fn true_probability(y: f64, z: f64) -> f64 {
    law(1. / (1. + (-y).exp()), z)
}
fn excess_crps(edges: &[f64; CELLS + 1], z: f64) -> f64 {
    // Integrate the squared difference of CDFs, not a draw of the response.
    let mut sum = 0.;
    for j in 0..CELLS {
        let lo = j as f64 / CELLS as f64;
        let hi = (j + 1) as f64 / CELLS as f64;
        let a = edges[j] - law(lo, z);
        let b = edges[j + 1] - law(hi, z);
        let slope = (b - a) / (hi - lo);
        sum -= slope * slope * (hi - lo);
        if j > 0 {
            sum += (a - slope * lo).powi(2) * (hi / lo).ln();
        }
        if j + 1 < CELLS {
            sum += (b + slope * (1. - hi)).powi(2) * ((1. - lo) / (1. - hi)).ln();
        }
    }
    sum
}
fn excess_absolute(median: f64, z: f64) -> f64 {
    let primitive = |y: f64| {
        let (a, b) = if y < 0. { (0., 1. + z) } else { (z, 1. - z) };
        (2. * a - 1.) * y + 2. * b * (y.exp().ln_1p() - LOG_TWO)
    };
    primitive(median) - primitive(inverse(0.5, z))
}

fn stamp(i: i64) -> Stamp {
    Stamp {
        series: 0,
        issued: 3 * i,
        received: 3 * i,
        valid: 3 * i + 1,
        clock: Clock::Receipts,
    }
}
fn pilot() -> Pilot {
    Pilot::new(0., PI / 3_f64.sqrt()).unwrap()
}

fn fit(sample: usize, signal: f64) -> Result<Model> {
    let names: Vec<_> = (0..WIDTH).map(|k| format!("x{k}")).collect();
    let schema = Schema::new(&names)?;
    let mut stream = Stream(FIT_SEED);
    let mut trainer = Trainer::new(schema.clone(), 3 * sample as i64, Clock::Receipts);
    let start = Instant::now();
    for i in 0..sample {
        let x = stream.row(i);
        let timing = stamp(i as i64);
        let value = inverse(stream.uniform(), signal * x[1]);
        let truth = Outcome {
            series: 0,
            valid: timing.valid,
            received: timing.valid + 1,
            value,
        };
        trainer.observe(Input::new(&schema, timing, pilot(), &x)?, truth, 1.)?;
    }
    let ingest = start.elapsed();
    let solve = Instant::now();
    let (model, report) = trainer.fit()?;
    let optimized = solve.elapsed();
    let bytes = model.to_bytes();
    let restored = Model::from_bytes(&bytes)?;
    assert_eq!(bytes, restored.to_bytes());
    eprintln!(
        "fit {sample} z={signal} ingest={:.5}s optimizer={:.5}s bytes={} steps={} gap={:.12e} budget={:.6}",
        ingest.as_secs_f64(),
        optimized.as_secs_f64(),
        bytes.len(),
        report.steps,
        report.gap,
        report.budget
    );
    Ok(restored)
}

fn assess(out: &mut impl Write, model: &Model, sample: usize, trained: f64, scenario: f64, stress: bool) -> Result<()> {
    let mut stream = Stream(CHECK_SEED);
    let mut totals = [0.; 4];
    for i in 0..NUM + 4 {
        let mut x = stream.row(i);
        if i >= NUM {
            x[2..].fill(if i >= NUM + 2 { 1. } else { -1. });
        }
        let z = x[1] * scenario;
        let input = Input::new(model.schema(), stamp(100_000 + i as i64), pilot(), &x)?;
        let f = model.forecast(input)?;
        if stress {
            let s = f.sensitivity()?;
            let all = s.possible_gain();
            let low = (i % 41) as f64 / 5. - 4.;
            let high = low + (i % 7) as f64 / 4.;
            let range = f.gain_range(low, high)?;
            write!(
                out,
                "{sample},{trained},{scenario},{i},{low},{high},{},{},{},{},{},{},{},{}",
                s.energy(),
                s.max_cdf_change(),
                all.lower,
                all.upper,
                range.lower,
                range.upper,
                s.reflected_gain(0.3)?,
                s.local_lower_bound(0.03)?
            )?;
            for v in f.boundaries() {
                write!(out, ",{v}")?;
            }
            writeln!(out)?;
            continue;
        }
        let median = f.median();
        let regret = excess_crps(f.boundaries(), z);
        let initial = z * z * (2. * LOG_TWO - 1.);
        let point = excess_absolute(median, z);
        let base = excess_absolute(0., z);
        let coverage = |p: f64| -> Result<f64> {
            Ok(true_probability(f.quantile(1. - p)?, z) - true_probability(f.quantile(p)?, z))
        };
        assert!(point >= -1e-12 && regret >= -1e-12);
        assert!((excess_crps(pilot().baseline().boundaries(), z) - initial).abs() < 1e-12);
        if i < NUM {
            for (v, a) in totals.iter_mut().zip([regret, initial, point, base]) {
                *v += a / NUM as f64;
            }
        }
        write!(
            out,
            "{sample},{trained},{scenario},{i},{z},{median},{initial},{regret},{base},{point},{},{}",
            coverage(0.1)?,
            coverage(0.025)?
        )?;
        for v in f.boundaries() {
            write!(out, ",{v}")?;
        }
        writeln!(out)?;
    }
    if stress {
        return Ok(());
    }
    eprintln!(
        "test {sample} fitted={trained} truth={scenario} CRPS excess {:.7}/{:.7} MAE excess {:.7}/{:.7}",
        totals[0], totals[1], totals[2], totals[3]
    );
    Ok(())
}
fn main() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut args = std::env::args().skip(1);
    let stress = match (args.next().as_deref(), args.next()) {
        (None, None) => false,
        (Some("--stress"), None) => true,
        _ => return Err("usage: known_law [--stress]".into()),
    };
    if stress {
        write!(
            out,
            "n,fitted,scenario,index,low,high,energy,maxdiff,lower,upper,local_lower,local_upper,gain30,radius003"
        )?;
    } else {
        write!(
            out,
            "n,fitted,scenario,index,z,median,base_crps,crps,base_mae,mae,p80,p95"
        )?;
    }
    for j in 0..=CELLS {
        write!(out, ",b{j}")?;
    }
    writeln!(out)?;
    for sample in [1024, 8192, 65536] {
        for z in [0., 0.6] {
            let model = fit(sample, z)?;
            assess(&mut out, &model, sample, z, z, stress)?;
            if z > 0. {
                assess(&mut out, &model, sample, z, -z, stress)?;
            }
        }
    }
    Ok(out.flush()?)
}
