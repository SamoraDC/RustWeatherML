//! Forecasts for reviewed successor packages. The V2 executable lives in production/v2.

use anyhow::{ensure, Result};
use chrono::Utc;
use clap::Parser;
use rust_weather_ml::{
    clock::hour_of,
    evaluation::verification::{health, Health, Persistence},
    models::logbook,
    production::{
        charts, forecast, live, readme,
        release::{check_forecast, Release},
        store,
    },
    stations::STATIONS,
};
use std::{fs, path::PathBuf};

const VERIFY_DAYS: i64 = 30;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Repository root.
    #[arg(long, default_value = ".")]
    project_root: PathBuf,
    /// Release channel. Both require a package compatible with this runtime.
    #[arg(long, default_value = "v4", value_parser = ["v3", "v4"])]
    candidate: String,
    /// Print the README block instead of writing any file.
    #[arg(long)]
    dry_run: bool,
    /// Offline check of a separately reviewed package. Fetches and writes nothing.
    #[arg(long, conflicts_with = "dry_run")]
    validate_only: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let root = |path: &str| args.project_root.join(path);
    let Release {
        bundle,
        metrics,
        model_id,
    } = Release::load(&root("models").join(&args.candidate), Utc::now().date_naive())?;
    if args.validate_only {
        println!("reviewed model {model_id} trained through {}", bundle.trained_through);
        return Ok(());
    }
    let start = Utc::now();
    let mut inputs = live::fetch(start)?;
    // Tie issuance to the completion of collection. A fetch spanning an hour boundary
    // would have selected a different history and lead grid. It needs a fresh issue.
    let issue = Utc::now();
    ensure!(
        issue >= start && hour_of(issue) == hour_of(start),
        "forecast collection crossed a UTC hour or clock moved backwards"
    );
    inputs.issue = issue;
    for problem in &inputs.problems {
        eprintln!("warning: {problem}");
    }
    let persistence = Persistence::capture(hour_of(issue), &inputs.series)?;
    let published = forecast::build(&bundle, &inputs);
    ensure!(logbook::abstentions() == 0, "numerical failure during forecast");
    check_forecast(&published)?;

    // V2 dashboards index every JSON in their directories. Never mix schemas.
    let output = root("data/releases").join(&args.candidate);
    let predictions = output.join("predictions");
    let scoreboard = store::verify_scheduled(&predictions, issue, VERIFY_DAYS, &model_id, &inputs.series)?;
    let expected: Vec<f64> = metrics
        .by_city
        .iter()
        .map(|s| s.map_or(f64::INFINITY, |s| s.mae))
        .collect();
    let health = health(&scoreboard, &expected);
    for (station, status) in STATIONS
        .iter()
        .zip(&health)
        .filter(|(_, h)| matches!(h, Health::Watch | Health::Retrain | Health::Incomplete))
    {
        eprintln!(
            "warning: live verification for {} requires attention ({status:?})",
            station.label
        );
    }

    let block = readme::block(&published, Some(&metrics), Some(&scoreboard));
    if args.dry_run {
        println!("{block}");
        return Ok(());
    }
    let path = root("README.md");
    let page = readme::rewrite(&fs::read_to_string(&path)?, &block)?;
    fs::create_dir_all(root("assets"))?;
    let (brazil, world): (Vec<_>, Vec<_>) = published.cities.iter().cloned().partition(|c| c.country_code == "BR");
    fs::write(root(readme::CHART_BRAZIL), charts::outlook(&brazil))?;
    fs::write(root(readme::CHART_WORLD), charts::outlook(&world))?;
    store::save_issued(&predictions, &published, issue, &model_id, persistence)?;
    fs::create_dir_all(output.join("monitoring_history"))?;
    let report = serde_json::json!({
        "generated_at_utc": published.generated_at_utc,
        "rain_brier_bounds_on_reference": scoreboard.tomorrow.rain_brier_bounds(),
        "window_days": VERIFY_DAYS,
        "model_sha256": model_id,
        "scoreboard": scoreboard,
        "health": STATIONS.iter().map(|s| s.city).zip(&health).collect::<std::collections::BTreeMap<_, _>>(),
    });
    fs::write(
        output.join("monitoring_history/scoreboard.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    fs::write(path, page)?;
    println!(
        "{} cities published at {}",
        published.cities.len(),
        published.generated_at_utc
    );
    Ok(())
}
