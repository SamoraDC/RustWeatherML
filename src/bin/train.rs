//! Rehearse a local candidate on isolated open data. Never writes to a release directory.
//! The default command reads only the local export and judges once. A separate, explicit
//! --out in the study cache can request a refit. This is not approval for operation.
use anyhow::{ensure, Context, Result};
use chrono::{Days, NaiveDate};
use clap::Parser;
use rust_weather_ml::{
    clock::{date_start, to_utc, Hour},
    data::CitySeries,
    evaluation::Chance,
    features::raw::Raw,
    models::master::Master,
    production::metrics::{Metrics, Warned},
    stations::STATIONS,
    training::{
        archive, distant,
        evaluate::{evaluate, replay, save, save_days, save_events},
        history,
        hourly::BEFORE,
        open, outputs, parallel,
        pipeline::{fit_all, Networks, HONEST},
        school::{self, Lessons, Pool},
    },
};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Where downloads and finished networks are kept between runs.
    #[arg(long, default_value = "data/cache/forward")]
    cache: PathBuf,
    /// Geographically separated lessons with a prefix-only normalization and known digest.
    #[arg(long, default_value = distant::OUTPUT)]
    pool: PathBuf,
    /// Explicitly refit after the internal check, into a NEW local study directory only.
    #[arg(long,conflicts_with_all=["judge_only","networks_only","preflight"])]
    out: Option<PathBuf>,
    /// First day of the archive (Open-Meteo keeps most models since February 2024).
    #[arg(long, default_value = "2024-02-01")]
    start: NaiveDate,
    /// Last day included. This executable only accepts the exploration period.
    #[arg(long, default_value = open::END)]
    end: NaiveDate,
    /// Read only the physically isolated archive. This is the default.
    #[arg(long)]
    open_data: Option<PathBuf>,
    /// Rehearse an alternative ingestion path using exact, bounded local API files.
    #[arg(long, conflicts_with = "open_data")]
    raw_cache: bool,
    /// Fail on a missing checkpoint rather than starting another fit.
    #[arg(long)]
    cached_only: bool,
    /// Check clocks, shapes, availability and inputs, then exit without fitting.
    #[arg(long)]
    preflight: bool,
    /// Populate the local network checkpoint cache and stop before fitting trees.
    #[arg(long)]
    networks_only: bool,
    /// Save monthly coverage counts.
    #[arg(long)]
    coverage: Option<PathBuf>,
    /// Store inspection artifacts for a trial, separate from any deployment path.
    #[arg(long, requires = "judge_only")]
    trial_dir: Option<PathBuf>,
    /// Days at the end that are held out to measure the error.
    #[arg(long, default_value_t = 126)]
    holdout_days: u64,
    /// Networks trained from different starting points and averaged.
    #[arg(long, default_value_t = 3)]
    networks: u64,
    /// Processor cores to keep busy. More of them make the computer hot rather than fast.
    #[arg(long, default_value_t = 2)]
    threads: usize,
    /// Retained for old commands. The study executable is always offline.
    #[arg(long)]
    offline: bool,
    /// Stop after measuring the error; nothing is saved to `out`.
    #[arg(long)]
    judge_only: bool,
    /// Write every forecast of the held-out days to this file.
    #[arg(long)]
    save_forecasts: Option<PathBuf>,
}

const EXPORT: &str = "data/cache/pesquisa/dados/explora_ms";

/// This function receives only the prefix before the embargo. The inner fit extracts
/// a strictly shorter prefix again in school::shelves.
fn fit_networks(
    args: &Args,
    cities: &[CitySeries],
    pool: &Pool,
    until: Hour,
    step: &impl Fn(&str),
) -> Result<Networks> {
    ensure!(
        cities.iter().all(|c| c.hour(c.len()) == until - BEFORE),
        "training prefix does not match cutoff"
    );
    let numbers: Vec<usize> = (0..cities.len()).collect();
    let raws = parallel(&numbers, args.threads, |&city| {
        Raw::new(&STATIONS[city], &cities[city], None)
    });
    let own = school::lessons(&pool.scales, &raws);
    drop(raws);
    let mut read: Vec<(&Lessons, usize)> = vec![(&pool.lessons, school::POOL)];
    read.extend(own.iter().map(|lessons| (lessons, school::CITIES)));
    step("lessons ready");

    let kept = outputs::checkpoint_dir(&args.cache)?;
    let taught = |until: Hour| -> Result<Vec<Master>> {
        let date = to_utc(until).format("%F");
        let one = |(seed, start): (u64, Master)| {
            let mark = school::fingerprint(&read, &start, seed, until, school::STEPS);
            let path = outputs::checkpoint(&kept, &format!("{date}-{seed}-{mark}.json"))?;
            if path.exists() {
                ensure!(fs::metadata(&path)?.len() <= 2 * 1024 * 1024, "oversized network file");
                let stored = school::restore_checkpoint(&fs::read(&path)?, &mark, &start)
                    .with_context(|| format!("invalid checkpoint {}", path.display()))?;
                step(&format!("using checkpoint {}", path.display()));
                return Ok(stored);
            }
            ensure!(!args.cached_only, "missing or changed checkpoint {}", path.display());
            let master = school::train(&read, &start, seed, until, school::STEPS, args.threads);
            ensure!(master.numbers().iter().all(|n| n.is_finite()), "nonfinite network");
            let draft = outputs::checkpoint(&kept, &format!("{date}-{seed}-{mark}.part-{}", std::process::id()))?;
            outputs::write_once(&draft, &school::save_checkpoint(&mark, &master)?)?;
            // Linking fails atomically if a concurrent run has already finished.
            fs::hard_link(&draft, &path)?;
            fs::remove_file(draft)?;
            step(&format!(
                "network {seed} of {} knows the days before {date}",
                args.networks
            ));
            Ok(master)
        };
        (1..)
            .zip(school::newborns(&pool.scales, args.networks))
            .map(one)
            .collect()
    };
    Ok(Networks {
        early: taught(until - BEFORE - HONEST)?,
        last: taught(until)?,
    })
}

fn planned_directory(cache: &Path, path: &Path) -> Result<()> {
    let p = outputs::artifact(cache, path)?;
    ensure!(
        !p.try_exists()?,
        "{} already exists. Preserve the previous experiment.",
        p.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let clock = Instant::now();
    let step = |what: &str| println!("[{:>5.0}s] {what}", clock.elapsed().as_secs_f32());
    outputs::cache_root(&args.cache)?;
    outputs::input(&args.pool, distant::OUTPUT)?;
    let load_pool = || -> Result<Pool> { Pool::load_separated(&args.pool).context("the separated teaching set") };
    for path in [&args.coverage, &args.save_forecasts].into_iter().flatten() {
        outputs::artifact(&args.cache, path)?;
    }
    for path in [&args.trial_dir, &args.out].into_iter().flatten() {
        planned_directory(&args.cache, path)?;
    }
    if let Some(p) = &args.save_forecasts {
        ensure!(!p.try_exists()?, "forecast file already exists");
    }
    ensure!(
        args.threads > 0 && args.networks > 0 && args.holdout_days > 0,
        "positive counts required"
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;

    let end = args.end;
    ensure!(
        args.start >= open::START.parse::<NaiveDate>()? && end <= open::END.parse::<NaiveDate>()?,
        "reserved periods are outside this study executable"
    );
    let holdout = end
        .checked_sub_days(Days::new(args.holdout_days - 1))
        .context("invalid holdout")?;
    let (judged, last) = (date_start(holdout), date_start(end) + 24);
    ensure!(
        date_start(args.start) + HONEST + 180 * 24 <= judged,
        "the networks need half a year of data before the rehearsal, which takes the {} days before the held-out ones",
        HONEST / 24
    );

    let rehearsal = judged - BEFORE - HONEST;
    ensure!(
        rehearsal >= date_start("2025-02-01".parse()?),
        "rehearsal before pool normalization cutoff"
    );
    let cities = if args.raw_cache {
        history::load(&args.cache, args.start, end, true)?
    } else {
        let dir = outputs::input(args.open_data.as_deref().unwrap_or(Path::new(EXPORT)), EXPORT)?;
        open::load(&dir, args.start, end, rehearsal)?
    };
    // These are declared delay assumptions, not proof of historical arrival.
    let cities: Vec<_> = cities
        .into_iter()
        .zip(&STATIONS)
        .map(|(c, station)| {
            let lag = c.report_delay().max(station.report_lag());
            c.with_report_delay(lag as u8)
        })
        .collect();
    let report = open::coverage(&cities, judged)?;
    if let Some(path) = &args.coverage {
        outputs::write_once(path, report.as_bytes())?;
    }
    step(&format!(
        "{} cities, {} to {end}, evaluation starts {holdout}, rehearsal starts {}",
        cities.len(),
        args.start,
        to_utc(rehearsal)
    ));

    let pool = load_pool()?;
    step("open data checks passed");
    if args.preflight {
        return Ok(());
    }
    let prefix = |until| {
        cities
            .iter()
            .map(|city| city.before(until - BEFORE))
            .collect::<Vec<_>>()
    };
    let study = prefix(judged);
    let trial_networks = fit_networks(&args, &study, &pool, judged, &step)?;
    if args.networks_only {
        return Ok(());
    }
    drop(pool);
    let early = args.trial_dir.as_ref().map(|_| trial_networks.early.clone());
    let trial = fit_all(&study, trial_networks, judged - BEFORE, args.threads)?;
    trial.bundle.validate()?;
    let school = &trial.bundle.workshop.school;
    step(&format!("trees have a say of {:.2?} at 1, 2 and 3 days", school.trees));
    let runs = replay(&cities, &trial, judged, args.threads);
    step("hourly replay complete");
    // Preserve the complete grid, even if the independent checks below
    // invalidate the experiment. A missing metrics file is not success.
    if let Some(path) = &args.save_forecasts {
        save(&runs, path)?;
    }
    if let Some(dir) = &args.trial_dir {
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(dir)?;
        trial.bundle.save(&dir.join("bundle.json.gz"))?;
        outputs::write_once(
            &dir.join("early.json"),
            &serde_json::to_vec(&early.context("missing early networks")?)?,
        )?;
        archive::save(&dir.join("forward.bin"), &study, &trial.trees)?;
        save_days(&trial.bundle, &runs, &dir.join("days.csv"))?;
        save_events(&trial.bundle, &runs, &dir.join("events.csv"))?;
        step("inspection artifacts saved");
    }
    let metrics = evaluate(&cities, &trial.bundle, &runs, judged, args.threads)?;
    ensure!(
        rust_weather_ml::models::logbook::abstentions() == 0,
        "a failed numerical check invalidated this trial"
    );
    if let Some(dir) = &args.trial_dir {
        outputs::write_once(
            &dir.join("metrics.json"),
            (serde_json::to_string_pretty(&metrics)? + "\n").as_bytes(),
        )?;
    }
    step(&format!("hold-out {holdout} to {end}"));
    print(&metrics);
    let Some(out) = args.out.as_ref() else {
        return Ok(());
    };
    metrics
        .worth_shipping()
        .context("experimental candidate failed its internal checks")?;
    drop(runs);
    drop(trial);
    drop(study);
    let study = prefix(last);
    let pool = load_pool()?;
    let trained = fit_networks(&args, &study, &pool, last, &step)?;
    drop(pool);
    let bundle = fit_all(&study, trained, last - BEFORE, args.threads)?.bundle;
    bundle.validate()?;
    ensure!(
        rust_weather_ml::models::logbook::abstentions() == 0,
        "refit failed numerical check"
    );
    let students = STATIONS
        .iter()
        .zip(&bundle.hourly.students)
        .filter(|(_, s)| s.is_some());
    let students: Vec<&str> = students.map(|(station, _)| station.label).collect();
    step(&format!(
        "refitted on an embargoed open prefix, students active in: {}",
        students.join(", ")
    ));

    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)?;
    bundle.save(&out.join("bundle.json.gz"))?;
    fs::write(out.join("metrics.json"), serde_json::to_string_pretty(&metrics)? + "\n")?;
    step(&format!("saved to {}", out.display()));
    Ok(())
}

fn print(metrics: &Metrics) {
    let join = |cells: Vec<String>| cells.join("  ");
    println!(
        "\n{:36}{:>24}{:>30}",
        "MAE °C (1, 2, 3 days ahead)", "all cities", "Brazil"
    );
    for (title, list) in [
        ("Hourly temperature", &metrics.hourly),
        ("Daily maximum", &metrics.max),
        ("Daily minimum", &metrics.min),
    ] {
        println!("{title}");
        for c in list {
            let cell = |r: usize| {
                join(
                    c.scores[r]
                        .iter()
                        .map(|s| s.map_or("-".into(), |s| format!("{:.2}", s.mae)))
                        .collect(),
                )
            };
            println!("  {:34}{:>24}{:>30}", c.name, cell(0), cell(1));
        }
    }
    let [hourly, max, min] = metrics.coverage.map(|c| 100.0 * c);
    println!("80 % ranges contain the truth: hourly {hourly:.0} %, maximum {max:.0} %, minimum {min:.0} %");

    println!("\nBrier score / right answers (1, 2, 3 days ahead)");
    for (title, list) in [
        ("Rain, whole day", &metrics.rain.day),
        ("Rain, three hours", &metrics.rain.three_hours),
        ("Thunder, whole day", &metrics.rain.thunder_day),
    ] {
        println!("{title}");
        for c in list {
            let cell = |r: usize| {
                let one =
                    |s: &Option<Chance>| s.map_or("-".into(), |s| format!("{:.3}/{:.0}%", s.brier, 100.0 * s.right));
                join(c.scores[r].iter().map(one).collect())
            };
            println!("  {:34}{:>30}{:>32}", c.name, cell(0), cell(1));
        }
    }
    let bins = metrics.rain.reliability.iter().enumerate();
    let bins = bins.filter_map(|(k, b)| b.map(|(n, f)| format!("{}0-{}0 %: {:.0} % of {n}", k, k + 1, 100.0 * f)));
    println!(
        "When the chance of rain was … it rained on:  {}",
        bins.collect::<Vec<_>>().join(" | ")
    );

    println!("\nWarnings (tomorrow, in 2 days)");
    for w in &metrics.warnings {
        let cell = |r: usize| {
            let one = |s: &Warned| format!("{}/{} caught, {}/{} true", s.caught, s.events, s.right, s.issued);
            join(w.scores[r].iter().map(one).collect())
        };
        println!("  {:14}{:>62} | Brazil {}", format!("{:?}", w.kind), cell(0), cell(1));
    }
    println!();
}
