//! Open, local diagnostic only. No fitting against the final quarter and no production output.
#[path = "support/carry.rs"]
mod carry;
use anyhow::{bail, ensure, Context, Result};
use rust_weather_ml::{
    clock::{date_start, to_utc, Hour},
    data::{CitySeries, LEADS},
    features::{
        hourly::{self, Hourly},
        raw::{self, Raw},
    },
    models::{
        bundle::Bundle,
        logbook,
        master::Master,
        workshop::{Apprentice, Estimate, School},
    },
    stations::STATIONS,
    training::{
        archive, evaluate,
        hourly::{chronological, BEFORE},
        open, outputs,
        pipeline::{Fitted, HONEST},
    },
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
const GRID: &str = "data/cache/pesquisa/dados/explora_ms";
const DIR: &str = "data/cache/r35";
const N: usize = 4;

fn main() -> Result<()> {
    let mode = std::env::args()
        .nth(1)
        .context("mode: inputs, prefix1..prefix4, seeds, lag, lag2 (separated), blocked, carry")?;
    let threads: usize = std::env::var("FIOS").unwrap_or_else(|_| "1".to_owned()).parse()?;
    ensure!((1..=4).contains(&threads));
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let here = match std::env::args().nth(2).as_deref() {
        None | Some("replication") => Path::new(DIR),
        Some("separated") if matches!(mode.as_str(), "seeds" | "blocked" | "lag" | "lag2" | "carry") => {
            Path::new("data/cache/r48")
        }
        _ => bail!("invalid trial or repeated input preparation"),
    };
    ensure!(std::env::args().len() <= 3, "too many arguments");
    let trial = here.join("trial");
    let cache = Path::new("data/cache");
    let from = date_start("2025-09-28".parse()?);
    let until = from - BEFORE;
    let first = until - HONEST;
    ensure!(first == date_start("2025-02-01".parse()?));
    let grid = open::load(
        &outputs::input(Path::new(GRID), GRID)?,
        open::START.parse()?,
        open::END.parse()?,
        first,
    )?;
    let stamp = Instant::now();
    let output = |name: &str| outputs::artifact(cache, &here.join(name));
    match mode.as_str() {
        "carry" => carry::run(&grid, here)?,
        "inputs" => inputs(&grid, first, &output("inputs.f32")?, &output("inputs.json")?)?,
        "seeds" => {
            let early: Vec<Master> = serde_json::from_slice(&fs::read(trial.join("early.json"))?)?;
            let bundle = Bundle::load(&trial.join("bundle.json.gz"))?;
            let school = &bundle.workshop.school;
            ensure!(early.len() == 3 && school.masters.len() == 3);
            ensure!(early.iter().all(|m| m.inputs == raw::names()
                && m.scales == school.masters[0].scales
                && m.numbers().len() == school.masters[0].numbers().len()
                && m.numbers().iter().all(|n| n.is_finite())));
            save_seeds(&grid, first, &early, school, &output("seeds.csv")?)?;
        }
        "lag" | "lag2" | "blocked" => {
            let len = (until - grid[0].start) as usize;
            let trees = archive::load(&trial.join("blocked.bin"), grid[0].start, len)?;
            if mode != "blocked" {
                let extra = usize::from(mode == "lag2");
                let bundle = Bundle::load(&trial.join("bundle.json.gz"))?;
                let fitted = Fitted { bundle, trees };
                let delayed: Vec<_> = grid
                    .into_iter()
                    .zip(&STATIONS)
                    .map(|(city, s)| city.with_report_delay((s.report_lag() + extra).min(24) as u8))
                    .collect();
                let replay = evaluate::replay(&delayed, &fitted, from, threads);
                ensure!(logbook::abstentions() == 0, "lag replay rejected a solve");
                evaluate::save(&replay, &output(if extra == 0 { "lagged.csv" } else { "lag2.csv" })?)?;
            } else {
                let mut out = BufWriter::new(File::create_new(output("blocked.csv")?)?);
                writeln!(out, "city,hour,lead,truth,prediction")?;
                let (mut lo, mut hi) = (until, grid[0].start);
                for (city, c) in grid.iter().enumerate() {
                    for (i, row) in trees[city].iter().enumerate() {
                        if row.iter().any(|v| v.is_finite()) {
                            lo = lo.min(c.hour(i));
                            hi = hi.max(c.hour(i) + 1);
                        }
                        if c.hour(i) >= first {
                            write_row(&mut out, c, city, i, *row)?;
                        }
                    }
                }
                // Only a missing NWP forecast can remove a key. A skipped truth is still a key.
                let edge = lo + (hi - lo) * 3 / 4;
                outputs::write_once(&output("folds.json")?, &serde_json::to_vec(&[lo, edge, hi])?)?;
                out.flush()?;
            }
        }
        m if m.starts_with("prefix") => {
            let k: usize = m["prefix".len()..].parse()?;
            ensure!((1..=N).contains(&k) && HONEST == 4 * 58 * 24);
            let span = HONEST / N as Hour;
            let lo = first + (k - 1) as Hour * span;
            let hi = lo + span;
            let path = output(&format!("prefix{k}.csv"))?;
            ensure!(!path.try_exists()?, "result exists");
            println!(
                "teacher {k} train < {} test [{} .. {})",
                to_utc(lo - BEFORE),
                to_utc(lo),
                to_utc(hi)
            );
            let model = chronological(&grid, lo)?;
            model.teacher.validate(hourly::N).map_err(anyhow::Error::msg)?;
            let mut bytes = Vec::new();
            writeln!(bytes, "city,hour,lead,truth,prediction")?;
            for (city, c) in grid.iter().enumerate() {
                let h = Hourly::new(city, &STATIONS[city], c);
                let indices = c.index(lo).context("start")?..c.index(hi).context("end")?;
                let answers = model.forecast_range(&h, indices.clone());
                for i in indices {
                    write_row(&mut bytes, c, city, i, answers[i])?;
                }
            }
            outputs::write_once(&output(&format!("prefix{k}.json"))?, &serde_json::to_vec(&model)?)?;
            outputs::write_once(&path, &bytes)?;
        }
        _ => bail!("mode: inputs, prefix1..prefix4, seeds, lag, lag2 (separated), blocked"),
    }
    println!("{mode} took {:.1}s", stamp.elapsed().as_secs_f64());
    Ok(())
}

fn write_row(w: &mut impl Write, c: &CitySeries, city: usize, i: usize, row: [f32; LEADS]) -> Result<()> {
    for (lead, v) in row.iter().enumerate() {
        ensure!(!v.is_infinite());
        writeln!(
            w,
            "{},{},{},{},{}",
            STATIONS[city].slug,
            c.hour(i),
            lead + 1,
            c.obs[i].temp,
            v
        )?;
    }
    Ok(())
}

fn inputs(grid: &[CitySeries], first: Hour, path: &Path, meta: &Path) -> Result<()> {
    let mut w = BufWriter::new(File::create_new(path)?);
    let mut rows = 0usize;
    for (city, c) in grid.iter().enumerate() {
        let h = Hourly::new(city, &STATIONS[city], c);
        let r = Raw::new(&STATIONS[city], c, None);
        for i in c.index(first).context("start")?..c.len() {
            for lead in 0..LEADS {
                let a = h.row(i, lead).unwrap_or([f32::NAN; hourly::N]);
                let b = r.row(i, lead).unwrap_or([f32::NAN; raw::N]);
                for v in a.into_iter().chain(b) {
                    ensure!(!v.is_infinite());
                    w.write_all(&v.to_le_bytes())?;
                }
                rows += 1;
            }
        }
    }
    w.flush()?;
    let description = serde_json::json!({"start":first,"stations":STATIONS.map(|s|s.slug),
        "rows":rows,"tree":hourly::names(),"network":raw::names()});
    outputs::write_once(meta, &serde_json::to_vec(&description)?)
}

// Empty memory on the first day of the archive, identical for both vintages.
// No logbook, no city tree, no use of a later network to construct the early forecast.
fn save_seeds(grid: &[CitySeries], first: Hour, early: &[Master], school: &School, path: &Path) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    write!(out, "city,hour,lead,truth")?;
    for name in ["early", "last"] {
        for seed in 0..=3 {
            write!(out, ",{name}{seed},{name}{seed}_sd")?;
        }
    }
    writeln!(out)?;
    for (city, c) in grid.iter().enumerate() {
        let r = Raw::new(&STATIONS[city], c, None);
        let mut stack = Vec::new();
        let run = |models: &[Master]| {
            let separate = School {
                masters: models.to_vec(),
                ..school.clone()
            };
            Apprentice::new(&separate, c.start).networks(models, &r, c.hour(c.len() - 1))
        };
        for models in [early, &school.masters[..]] {
            stack.push(run(models));
            for m in models {
                stack.push(run(std::slice::from_ref(m)));
            }
        }
        for i in c.index(first).context("start")?..c.len() {
            for lead in 0..LEADS {
                write!(
                    out,
                    "{},{},{},{}",
                    STATIONS[city].slug,
                    c.hour(i),
                    lead + 1,
                    c.obs[i].temp
                )?;
                for series in &stack {
                    let Estimate { value, spread } = series[i][lead];
                    ensure!(
                        (value.is_nan() && spread.is_nan()) || (value.is_finite() && spread.is_finite() && spread > 0.)
                    );
                    write!(out, ",{value},{spread}")?;
                }
                writeln!(out)?;
            }
        }
        println!("seeds {}", STATIONS[city].slug);
    }
    Ok(out.flush()?)
}
