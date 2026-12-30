//! Fixed learner and controls for Amendment 51. Disjoint routines for fit,
//! generating unlabelled forecasts and scoring the exact frozen forecasts.
use super::{
    features::{Row, NAMES, WIDTH},
    first, lag, Directory, FIT, HOURS, TEST,
};
use anyhow::{ensure, Result};
use probability_flux::{Clock, Forecast, Input, Model, Outcome, Schema, Stamp, Trainer};
use serde_json::json;

const ROTATE: usize = 31 * 24;

#[derive(Copy, Clone, PartialEq)]
enum Arm {
    Full,
    Static,
    Magnitude,
    Old,
    Residual,
}
const ARMS: [Arm; 5] = [Arm::Full, Arm::Static, Arm::Magnitude, Arm::Old, Arm::Residual];
impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Static => "static",
            Self::Magnitude => "magnitude",
            Self::Old => "old",
            Self::Residual => "residual",
        }
    }
    fn schema(self) -> Result<Schema> {
        let width = match self {
            Self::Static => 3,
            Self::Magnitude => 15,
            _ => WIDTH,
        };
        Ok(Schema::new(&NAMES[..width])?)
    }
    fn input<'a>(
        self,
        schema: &'a Schema,
        rows: &[Row],
        i: usize,
        train: bool,
        work: &'a mut [f64; WIDTH],
    ) -> Result<Input<'a>> {
        let row = rows[i];
        let (city, valid, lead) = (row.0[0] as u32, row.0[1] as i64, row.0[2] as i64);
        let issued = valid - 24 * lead;
        let series = if self == Self::Residual {
            city * 3 + lead as u32 - 1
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
        work.copy_from_slice(row.x());
        if self == Self::Old {
            let earlier = if train {
                // Disjoint city slices. Circular control only within the fit set.
                (i + (FIT - ROTATE) * 3) % (FIT * 3)
            } else {
                i.checked_sub(ROTATE * 3)
                    .ok_or_else(|| anyhow::anyhow!("invalid history"))?
            };
            ensure!(rows[earlier].0[0] == row.0[0] && rows[earlier].0[2] == row.0[2]);
            work[3..].copy_from_slice(&rows[earlier].x()[3..]);
        }
        Ok(Input::new(schema, stamp, row.pilot()?, &work[..schema.width()])?)
    }
}

fn before() -> i64 {
    first() + FIT as i64 + 24
}

/// The target placebo rotates among observed keys only. No validation response
/// participates. This synthetic outcome may differ by lead by construction.
fn permute(rows: &[Row], truth: &[f64]) -> Result<Vec<f64>> {
    ensure!(rows.len() == 3 * FIT && truth.len() == FIT);
    let mut labels = vec![f64::NAN; 3 * FIT];
    for hour in 0..24 {
        let times: Vec<_> = (hour..FIT).step_by(24).filter(|&t| truth[t].is_finite()).collect();
        for (j, &t) in times.iter().enumerate() {
            let source = times[(j + times.len() - 31 % times.len()) % times.len()];
            for lead in 0..3 {
                let from = rows[source * 3 + lead].pilot()?;
                let to = rows[t * 3 + lead].pilot()?;
                labels[t * 3 + lead] = to.center() + to.sd() * ((truth[source] - from.center()) / from.sd());
            }
        }
    }
    Ok(labels)
}

pub fn fit(dir: &Directory) -> Result<()> {
    // No read of weather archives, evaluation labels, network files, or trial results.
    let all = dir.inputs(FIT, 0)?;
    let targets = dir.targets(FIT)?;
    let mut reports = serde_json::Map::new();
    for arm in ARMS {
        let schema = arm.schema()?;
        let mut trainer = Trainer::new(schema.clone(), before(), Clock::Nominal);
        for city in 0..dir.cities() {
            let rows = &all[city * 3 * FIT..(city + 1) * 3 * FIT];
            let truth = &targets[city * FIT..(city + 1) * FIT];
            let n = truth.iter().filter(|v| v.is_finite()).count();
            ensure!(n > 0);
            let synthetic = if arm == Arm::Residual {
                Some(permute(rows, truth)?)
            } else {
                None
            };
            let mut record = |i: usize| -> Result<()> {
                let t = i / 3;
                if !truth[t].is_finite() {
                    return Ok(());
                }
                let value = synthetic.as_ref().map_or(truth[t], |y| y[i]);
                let mut work = [0.; WIDTH];
                let case = arm.input(&schema, rows, i, true, &mut work)?;
                let Stamp { series, valid, .. } = case.stamp();
                let received = valid + lag(city, 0, dir.simulated) as i64;
                let label = Outcome {
                    series,
                    valid,
                    received,
                    value,
                };
                trainer.observe(case, label, 1. / n as f64)?;
                Ok(())
            };
            if arm == Arm::Residual {
                for l in 0..3 {
                    for i in (l..rows.len()).step_by(3) {
                        record(i)?;
                    }
                }
            } else {
                for i in 0..rows.len() {
                    record(i)?;
                }
            }
        }
        let (model, r, gradient) = trainer.fit_with_gradient()?;
        dir.write(&format!("{}.gradient", arm.name()), &serde_json::to_vec(&gradient)?)?;
        let bytes = model.to_bytes();
        ensure!(Model::from_bytes(&bytes)?.to_bytes() == bytes);
        ensure!((r.weight - (dir.cities() * 3) as f64).abs() < 1e-8 && r.penalized_loss <= r.initial_crps + 1e-10);
        dir.write(&format!("{}.flux", arm.name()), &bytes)?;
        reports.insert(
            arm.name().to_string(),
            json!({
                "weight":r.weight,"observations":r.observations,"initial":r.initial_crps,
                "crps":r.final_crps,"objective":r.penalized_loss,"gap":r.gap,"steps":r.steps,
                "budget":r.budget,"active":r.active_features,"schema":schema.names(),
            }),
        );
        println!("{} {r:?}", arm.name());
    }
    dir.write("fit.json", &serde_json::to_vec_pretty(&reports)?)
}

pub struct Bank(Vec<(Arm, Model)>);
impl Bank {
    pub fn read(dir: &Directory) -> Result<Self> {
        let mut bank = Vec::new();
        for arm in ARMS {
            let b = dir.read(&format!("{}.flux", arm.name()))?;
            let model = Model::from_bytes(&b)?;
            ensure!(model.to_bytes() == b && model.trained_before() == before() && *model.schema() == arm.schema()?);
            ensure!(model.clock() == Clock::Nominal);
            bank.push((arm, model));
        }
        Ok(Self(bank))
    }

    // No access to the verifying temperature or to a file name here.
    fn forecasts(&self, rows: &[Row], i: usize) -> Result<Vec<Forecast>> {
        let mut answers = Vec::with_capacity(6);
        answers.push(rows[i].pilot()?.baseline());
        for (arm, model) in &self.0 {
            let mut work = [0.; WIDTH];
            let input = arm.input(model.schema(), rows, i, false, &mut work)?;
            answers.push(model.forecast(input)?);
        }
        Ok(answers)
    }

    pub fn predict(&self, rows: &[Row]) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        ensure!(rows.len().is_multiple_of(HOURS * 3));
        for city in rows.chunks_exact(HOURS * 3) {
            for i in TEST * 3..HOURS * 3 {
                for f in self.forecasts(city, i)? {
                    let median = f.median();
                    let values = [
                        median,
                        f.mean(),
                        f.quantile(0.025)?,
                        f.quantile(0.1)?,
                        f.quantile(0.9)?,
                        f.quantile(0.975)?,
                        f.probability(median - 1., median + 1.)?,
                    ];
                    for v in values.into_iter().chain(f.density_ratios()) {
                        ensure!(v.is_finite());
                        data.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        Ok(data)
    }

    pub fn score(&self, dir: &Directory, extra: usize) -> Result<()> {
        let stream = dir.inputs(HOURS, extra)?;
        ensure!(
            self.predict(&stream)? == dir.read(&format!("forecast{extra}.bin"))?,
            "model or forecasts changed before verification"
        );
        let truths = dir.targets(HOURS)?;
        let mut data = Vec::new();
        for (k, rows) in stream.chunks_exact(HOURS * 3).enumerate() {
            for i in TEST * 3..HOURS * 3 {
                let y = truths[k * HOURS + i / 3];
                for f in self.forecasts(rows, i)? {
                    let pair = if y.is_finite() {
                        [f.cdf(y)?, f.crps(y)?]
                    } else {
                        [f64::NAN; 2]
                    };
                    for v in pair {
                        data.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        dir.write(&format!("scores{extra}.bin"), &data)
    }
}
