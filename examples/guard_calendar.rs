//! Reweight registered weeks without breaking the pairing across weather stations.
use anyhow::{bail, ensure, Context, Result};
use chrono::{NaiveDate, TimeDelta};
use rust_weather_ml::{
    evaluation::{
        calendar::{assess, Stress},
        uncertainty::{compare, Pair},
    },
    stations::STATIONS,
};
use serde::Serialize;
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader, Write},
};

const WEEK: usize = 168;
const LEADS: usize = 3;
const START: &str = "city,hour,lead,truth,";
struct Point {
    y: f64,
    a: f64,
    b: f64,
}
#[derive(Serialize)]
struct Calendar {
    eligible: Vec<usize>,
    scheduled: usize,
    ignored_tail: usize,
    fallback: usize,
    complete: bool,
    reported: Stress,
    rounding: Stress,
    lower: Stress,
}
fn assess_pairs(series: &[Point], hours: usize) -> Result<Calendar> {
    let w = hours / WEEK;
    let n = STATIONS.len();
    let mut counts = vec![0; n];
    let mut fallback = 0;
    let mut totals = vec![[0.; 3]; w];
    let mut covered = vec![false; w];
    let mut leads = [false; LEADS];
    ensure!(w > 1 && series.len() == hours * LEADS * n);
    for (city, block) in series.chunks_exact(hours * LEADS).enumerate() {
        let mut sums = vec![[0.; 3]; w];
        for (t, row) in block.as_chunks::<LEADS>().0.iter().take(w * WEEK).enumerate() {
            let y = row[0].y;
            ensure!(row.iter().all(|p| p.y.to_bits() == y.to_bits()), "lead-dependent truth");
            if y.is_nan() {
                continue;
            }
            let mut pairs = vec![];
            for (idx, v) in row.iter().enumerate() {
                if v.a.is_nan() {
                    continue;
                }
                leads[idx] = true;
                let b = if v.b.is_finite() {
                    v.b
                } else {
                    fallback += 1;
                    v.a
                };
                pairs.push(Pair {
                    reference: v.a,
                    candidate: b,
                });
            }
            if pairs.is_empty() {
                continue;
            }
            counts[city] += pairs.len();
            let a = compare(y, 0.5, 1., &pairs)
                .context("invalid physical temperatures")?
                .absolute;
            covered[t / WEEK] = true;
            for (cell, x) in sums[t / WEEK].iter_mut().zip([a.reported, a.uniform, a.low]) {
                *cell += x;
            }
        }
        ensure!(counts[city] > 0, "station without eligible keys");
        for (total, x) in totals.iter_mut().zip(sums) {
            for (d, z) in total.iter_mut().zip(x) {
                *d += z * w as f64 / (n * counts[city]) as f64;
            }
        }
    }
    let stress = |j: usize| assess(&totals.iter().map(|v| v[j]).collect::<Vec<_>>());
    let complete = fallback == 0 && covered.iter().all(|v| *v) && leads.iter().all(|v| *v);
    Ok(Calendar {
        eligible: counts,
        scheduled: n * w * WEEK * LEADS,
        ignored_tail: n * (hours % WEEK) * LEADS,
        fallback,
        complete,
        reported: stress(0)?,
        rounding: stress(1)?,
        lower: stress(2)?,
    })
}

fn main() -> Result<()> {
    let a = env::args().collect::<Vec<_>>();
    ensure!(
        a.len() == 4,
        "guard_calendar legacy|native|separated|both|flux input.csv output.json"
    );
    let (source, start, hours, challenger, comparisons) = match &*a[1] {
        "legacy" => (
            "v3,half,new,J0,J1,J2,J3,J1_placebo",
            "2025-02-01",
            365 * 24,
            "J1",
            &["v3"][..],
        ),
        "native" | "separated" => (
            "v3,J3,J1,trees,own,published",
            "2025-09-28",
            126 * 24,
            "published",
            &["v3", "J1"][..],
        ),
        "flux" => (
            "lagged,v3,J1,pilot,full,static,magnitude,old,residual",
            "2025-09-28",
            126 * 24,
            "full",
            &["lagged", "v3", "J1", "pilot"][..],
        ),
        "both" => (
            "v3,J3,J1,trees,own,published,trees48,own48,published48,network,network48",
            "2025-09-28",
            126 * 24,
            "published48",
            &["published"][..],
        ),
        _ => bail!("unregistered schedule"),
    };
    let first = start.parse::<NaiveDate>()?.and_hms_opt(0, 0, 0).context("date")?;
    let stamps = (0..hours)
        .map(|j| (first + TimeDelta::hours(j as i64)).format("%FT%H").to_string())
        .collect::<Vec<_>>();
    let mut input = BufReader::new(File::open(&a[2])?).lines();
    let header = input.next().context("empty calendar")??;
    ensure!(header == format!("{START}{source}"), "wrong comparison");
    let fields = header.split(',').collect::<Vec<_>>();
    let ix = |k: &str| fields.iter().position(|c| *c == k).context("missing column");
    let forecast = ix(challenger)?;
    let wanted = comparisons.iter().map(|k| ix(k)).collect::<Result<Vec<_>>>()?;
    let mut pairs: Vec<Vec<Point>> = (0..comparisons.len())
        .map(|_| Vec::with_capacity(hours * LEADS * STATIONS.len()))
        .collect();
    for s in &STATIONS {
        for t in &stamps {
            for l in 1..=LEADS {
                let text = input.next().context("truncated schedule")??;
                let cells: Vec<_> = text.split(',').collect();
                ensure!(
                    cells.len() == fields.len()
                        && cells[0] == s.slug
                        && cells[1] == t
                        && cells[2].parse::<usize>()? == l,
                    "wrong calendar"
                );
                let read = |i: usize| -> Result<f64> {
                    let x = if a[1] == "flux" {
                        cells[i].parse::<f64>()?
                    } else {
                        f64::from(cells[i].parse::<f32>()?)
                    };
                    ensure!(!x.is_infinite(), "nonfinite");
                    Ok(x)
                };
                let y = read(3)?;
                let b = read(forecast)?;
                for (list, &col) in pairs.iter_mut().zip(&wanted) {
                    list.push(Point { y, a: read(col)?, b });
                }
            }
        }
    }
    ensure!(input.next().is_none(), "unexpected rows");
    let mut report = serde_json::json!({});
    for (rows, &base) in pairs.iter().zip(comparisons) {
        let outcome = assess_pairs(rows, hours)?;
        println!(
            "{base} to {challenger} margin {:+.7} °C, critical variation {:?}, omissions {}",
            outcome.reported.average, outcome.reported.break_even, outcome.fallback
        );
        report[base] = serde_json::to_value(outcome)?;
    }
    let mut dest = File::create_new(&a[3])?;
    writeln!(dest, "{}", serde_json::to_string_pretty(&report)?)?;
    Ok(dest.sync_all()?)
}
