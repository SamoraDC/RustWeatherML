//! H51a. Build the weather predictors. No H51 fitting, scores or selection here.
use super::{
    features::{Reading, Row},
    first, lag, FIT, HOURS, OFFSET, TEST,
};
use anyhow::{ensure, Context, Result};
use rust_weather_ml::{
    data::{CitySeries, CLOUD, DEW, LEADS, RADIATION, WIND},
    features::{
        hourly::{self, Hourly},
        raw::{self, Raw},
    },
    models::{
        bundle::{Bundle, HourlyModel},
        gbdt::Forest,
        logbook::{self, Logbook},
        master::Master,
        workshop::{Apprentice, School},
    },
    stations::STATIONS,
    training::{
        open, outputs,
        rehearsal::{likeness, TRUST},
    },
};
use std::{fs, path::Path};
const GRID: &str = "data/cache/pesquisa/dados/explora_ms";
const TRIAL: &str = "data/cache/r48/trial";
const SPAN: usize = 58 * 24;

pub fn grid(hours: usize, extra: usize) -> Result<Vec<CitySeries>> {
    ensure!(matches!(hours, FIT | HOURS) && extra <= 1);
    let start = first();
    let data = open::load(
        &outputs::input(Path::new(GRID), GRID)?,
        open::START.parse()?,
        open::END.parse()?,
        start,
    )?;
    data.into_iter()
        .enumerate()
        .map(|(city, c)| {
            ensure!(c.len() == OFFSET + HOURS && c.hour(OFFSET) == start);
            Ok(c.before(start + hours as i64)
                .with_report_delay(lag(city, extra, false) as u8))
        })
        .collect()
}

struct Teachers {
    early: School,
    late: Option<School>,
    trees: Vec<Forest>,
}
fn school(masters: Vec<Master>) -> Result<School> {
    ensure!(masters.len() == 3);
    ensure!(masters.iter().all(|m| m.inputs == raw::names()
        && m.scales == masters[0].scales
        && m.numbers().len() == rust_weather_ml::models::master::plan(raw::N)[9].end
        && m.numbers().iter().all(|n| n.is_finite())));
    Ok(School {
        masters,
        likeness: likeness(),
        trust: TRUST,
        usual: 1.,
        reach: [0.; 3],
        trees: [0.; 3],
    })
}
impl Teachers {
    fn read(test: bool) -> Result<Self> {
        let dir = Path::new(TRIAL);
        let get = |path: &Path| outputs::artifact(Path::new("data/cache"), path);
        let early = school(serde_json::from_slice(&fs::read(get(&dir.join("early.json"))?)?)?)?;
        let mut trees = vec![];
        for k in 1..=4 {
            let p = Path::new("data/cache/r35").join(format!("prefix{k}.json"));
            let h: HourlyModel = serde_json::from_slice(&fs::read(get(&p)?)?)?;
            ensure!(h.students.iter().all(Option::is_none));
            trees.push(h.teacher);
        }
        let late = if test {
            let b = Bundle::load(&get(&dir.join("bundle.json.gz"))?)?;
            let last = school(b.workshop.school.masters)?;
            ensure!(
                last.masters[0].scales == early.masters[0].scales,
                "vintage scaling changed"
            );
            trees.push(b.hourly.teacher);
            Some(last)
        } else {
            None
        };
        for tree in &trees {
            tree.validate(hourly::N).map_err(anyhow::Error::msg)?;
        }
        Ok(Self { early, late, trees })
    }
    fn city(&self, city: usize, c: &CitySeries, offset: usize) -> Result<Vec<Row>> {
        let h = Hourly::new(city, &STATIONS[city], c);
        let r = Raw::new(&STATIONS[city], c, None);
        let run = |s: &School| Apprentice::new(s, c.start).networks(&s.masters, &r, c.hour(c.len() - 1));
        let early = run(&self.early);
        let late = self.late.as_ref().map(run);
        let mut book = Logbook::new(&self.early.likeness, c.hour(offset));
        let mut rows = Vec::with_capacity((c.len() - offset) * LEADS);
        let delay = c.report_delay();
        for i in offset..c.len() {
            let t = i - offset;
            let hour = c.hour(i);
            let k = if t >= TEST { 4 } else { (t / SPAN).min(3) };
            let tree = self.trees.get(k).context("teacher vintage")?;
            let net = if t >= TEST {
                late.as_ref().context("late networks")?
            } else {
                &early
            };
            let lk = &self.early.likeness;
            for lead in 0..LEADS {
                let row = h
                    .row(i, lead)
                    .with_context(|| format!("missing tree input {city}/{hour}/{lead}"))?;
                let teacher = h.mean(i, lead) + tree.predict(&row);
                let z = r.row(i, lead).context("missing network input")?;
                let place = lk.place(&self.early.masters[0].scales.apply(&z));
                let shift = book.shift_with_lag(lk, hour, lead, &place, delay);
                let stretch = book.stretch_with_lag(lk, 1., hour, lead, &place, delay);
                let network = net[i][lead].value;
                let rms = net[i][lead].spread;
                let info = Reading {
                    network,
                    rms,
                    teacher,
                    shift,
                    stretch,
                    members: c.temp[i][lead],
                    weather: [DEW, CLOUD, WIND, RADIATION].map(|j| c.phys[i][lead][j]),
                }
                .make(city, hour, lead, delay)?;
                rows.push(info);
                // Feedback is written *after* the forecast. Logbook limits subsequent
                // queries by lead, vintage and verification delay, including same-hour hits.
                let y = c.obs[i].temp;
                let error = ((f64::from(y) - info.pilot()?.center()) / f64::from(rms)) as f32;
                book.write(hour, lead, &place, (y - network) / rms, error);
            }
        }
        ensure!(logbook::abstentions() == 0, "ill-conditioned memory solve");
        Ok(rows)
    }
}

pub fn calculate(grid: &[CitySeries], hours: usize, buf: &mut Vec<u8>) -> Result<()> {
    let teachers = Teachers::read(hours == HOURS)?;
    ensure!(grid.len() == STATIONS.len());
    for (city, c) in grid.iter().enumerate() {
        ensure!(c.len() == OFFSET + hours);
        for row in teachers.city(city, c, OFFSET)? {
            row.append(buf);
        }
        println!("constructed {} × {hours} × 3", STATIONS[city].slug);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_weather_ml::models::master::{plan, Scales};
    #[test]
    fn unavailable_reports_do_not_change_the_delayed_pilot() -> Result<()> {
        let days = 39;
        let mut base = CitySeries::new(first(), days * 24);
        for i in 0..base.len() {
            for l in 0..3 {
                base.temp[i][l] = std::array::from_fn(|k| 20. + (i % 24) as f32 / 6. + k as f32 * 0.1);
                base.precip[i][l] = [0.; 7];
                base.phys[i][l] = [1.; 10];
            }
            base.obs[i].temp = 22. + (i % 24) as f32 / 6.;
            base.obs[i].dew = 17.;
        }
        let scales = Scales {
            mean: vec![0.; raw::N],
            scale: vec![20.; raw::N],
            unit: 1.,
        };
        let master = Master::new(
            raw::names(),
            scales,
            (0..plan(raw::N)[9].end)
                .map(|i| (i as f32 * 3.8).sin() * 0.03)
                .collect(),
        );
        let teachers = Teachers {
            early: school(vec![master; 3])?,
            late: None,
            trees: vec![Forest::constant(0.)],
        };
        let offset = 18 * 24;
        let issue = 34 * 24;
        for delay in [1, 2, 24] {
            let original = base.clone().with_report_delay(delay);
            let mut changed = original.clone();
            for obs in &mut changed.obs[issue + 1 - delay as usize..] {
                obs.temp = -79.;
                obs.dew = -78.;
                obs.rain = 9.;
            }
            let a = teachers.city(0, &original, offset)?;
            let b = teachers.city(0, &changed, offset)?;
            for (j, (first, second)) in a.iter().zip(&b).enumerate() {
                let lead = (j % 3) + 1;
                let issued = offset as i64 + (j / 3) as i64 - lead as i64 * 24;
                if issued <= issue as i64 {
                    assert_eq!(
                        first.0.map(f64::to_bits),
                        second.0.map(f64::to_bits),
                        "invalid maturity at {j}, lag {delay}"
                    );
                }
            }
            assert!(
                a.iter().zip(b).any(|(x, y)| x.0[21] != y.0[21]),
                "poison had no later effect"
            );
        }
        Ok(())
    }
}
