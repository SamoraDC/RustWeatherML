//! L4. Replay five fixed regional networks and verify every historical forecast before scoring any extreme.
//! Training labels never fill missing predictions. This use of the archived pool cannot certify issue times.
mod regional_input;
use anyhow::{ensure, Result};
use regional_input::*;
use rust_weather_ml::models::{
    apprentice::Memory,
    master::{plan, Master},
};
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Net {
    params: Vec<f32>,
    source: String,
}
#[derive(Default)]
struct Difference {
    max: [f64; 2],
    sum: [f64; 2],
    n: usize,
    failures: usize,
}
impl Difference {
    fn check(&mut self, y: [f64; 2], ref_value: &[f32]) {
        for k in 0..2 {
            let d = (y[k] - f64::from(ref_value[k])).abs();
            self.max[k] = self.max[k].max(d);
            self.sum[k] += d;
            self.failures += usize::from(!d.is_finite() || d > 0.005);
        }
        self.n += 1;
    }
}

/// A station teaches with the eight slots of D-2. At prediction the current target is never an input.
/// Inputs representing prior reports were built at t-24, including that nominal hour, as in the old study.
fn replay(net: &Master, data: &[f32], phase: usize) -> Result<Vec<[f64; 2]>> {
    let row = |t: usize| &data[t * SIZE..][..SIZE];
    let mut memory = Memory::new(net.directions());
    let mut forecasts = Vec::with_capacity(HOURS);
    let unit = net.scales.unit;
    for day in 0..T / 24 {
        if day >= 2 {
            memory.fade(net.keep());
            let past = day - 2;
            if past >= 14 {
                for i in 0..8 {
                    let r = row(past * 24 + 3 * i + phase);
                    let target = r[0] - r[1];
                    if target.is_finite() {
                        net.look(&r[2..]).teach(&mut memory, f64::from(target), 1.);
                    }
                }
            }
        }
        if day < FIRST / 24 {
            continue;
        }
        let state = memory.recall();
        for t in day * 24..day * 24 + 24 {
            let r = row(t);
            if !r[1].is_finite() {
                forecasts.push([f64::NAN; 2]);
                continue;
            }
            let (m, s) = net.look(&r[2..]).forecast(&state);
            ensure!(m.is_finite() && s > 0. && s.is_finite() && unit > 0.);
            forecasts.push([m / unit, s / unit]);
        }
    }
    Ok(forecasts)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args == ["verify"] || args == ["complete"],
        "expected verify or complete"
    );
    let verify = args == ["verify"];
    let base = Path::new(DIR);
    let meta = metadata()?;
    let mut raw = File::open(base.join("hours.f32"))?;
    let mut reference = File::open(base.join("reference.f32"))?;
    ensure!(reference.metadata()?.len() as usize == STATIONS * HOURS / 3 * 2 * 4);
    if !verify {
        let previous: serde_json::Value = serde_json::from_slice(&fs::read(base.join("restore.json"))?)?;
        ensure!(previous["failures"] == 0 && previous["n"].as_u64().is_some_and(|n| n > 1_000_000));
    }
    let mut diff = Difference::default();
    for (k, split) in meta.splits.iter().enumerate() {
        let file: Net = serde_json::from_slice(&fs::read(base.join(format!("net-{k}.json")))?)?;
        ensure!(file.source == format!("net_cru_temp_plain_s1_k{k}.pt") && file.params.len() == plan(FEATURES)[9].end);
        ensure!(file.params.iter().all(|a| a.is_finite()));
        let network = Master::new(meta.inputs.clone(), meta.scales.clone(), file.params);
        let part = base.join(format!("region-{k}.part"));
        let mut dest = if verify {
            None
        } else {
            Some(BufWriter::new(File::create(&part)?))
        };
        for i in 0..STATIONS {
            let held_out = split.test.binary_search(&i).is_ok();
            if !held_out && (verify || split.train.binary_search(&i).is_err()) {
                if let Some(f) = &mut dest {
                    f.write_all(&f32::NAN.to_le_bytes().repeat(HOURS * 2))?;
                }
                continue;
            }
            let data = floats(&mut raw, i * T * SIZE, T * SIZE)?;
            let phase = i % 20 % 3;
            let predictions = replay(&network, &data, phase)?;
            if held_out {
                let values = floats(&mut reference, i * HOURS / 3 * 2, HOURS / 3 * 2)?;
                for t in (phase..HOURS).step_by(3) {
                    let r = &data[(FIRST + t) * SIZE..];
                    if (r[0] - r[1]).is_finite() {
                        diff.check(predictions[t], &values[t / 3 * 2..][..2]);
                    }
                }
            }
            if let Some(f) = &mut dest {
                for (t, [m, s]) in predictions.into_iter().enumerate() {
                    let mean = f64::from(data[(FIRST + t) * SIZE + 1]) + m * meta.scales.unit;
                    let sd = s * meta.scales.unit;
                    f.write_all(&(mean as f32).to_le_bytes())?;
                    f.write_all(&(sd as f32).to_le_bytes())?;
                }
            }
        }
        if let Some(mut f) = dest {
            f.flush()?;
            ensure!(f.get_ref().metadata()?.len() == (STATIONS * HOURS * 2 * 4) as u64);
            if diff.failures == 0 {
                fs::rename(part, base.join(format!("region-{k}.f32")))?;
            }
        }
        eprintln!(
            "through fold {k}: {} pairs, max {:?}, failures {}",
            diff.n, diff.max, diff.failures
        );
    }
    let report =
        serde_json::json!({"n":diff.n,"max":diff.max,"mean":diff.sum.map(|v|v/diff.n as f64),"failures":diff.failures});
    fs::write(
        base.join(if verify { "restore.json" } else { "complete.json" }),
        serde_json::to_vec_pretty(&report)?,
    )?;
    ensure!(
        diff.failures == 0 && diff.n > 1_000_000,
        "insufficient numerical agreement"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_weather_ml::models::master::Scales;
    #[test]
    fn planted_future_label_only_changes_the_admissible_day() {
        let mut params = vec![0.; plan(FEATURES)[9].end];
        params[plan(FEATURES)[7].start + 1] = 0.5;
        let net = Master::new(
            vec![String::new(); FEATURES],
            Scales {
                mean: vec![0.; FEATURES],
                scale: vec![1.; FEATURES],
                unit: 1.,
            },
            params,
        );
        let mut obs = vec![0.; T * SIZE];
        let normal = replay(&net, &obs, 0).unwrap();
        obs[FIRST * SIZE] = 20.;
        let perturbed = replay(&net, &obs, 0).unwrap();
        assert_eq!(&normal[..48], &perturbed[..48]);
        assert_ne!(normal[48][0], perturbed[48][0]);
    }
}
