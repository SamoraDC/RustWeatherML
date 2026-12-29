//! Independent scorer. Input must explicitly contain every UTC key, including missing observations.
//! No fitted model or training code enters this program. Usage: paired reference|trial|separation|flux input.csv output.json
use anyhow::{bail, ensure, Context, Result};
use chrono::{Duration, NaiveDate};
use rust_weather_ml::{
    evaluation::panel::{Key, Plan, Prediction, Target},
    stations::STATIONS,
};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{BufRead, BufReader, Write},
};

const WEEK: usize = 168;

#[derive(Default, Clone)]
struct Cell {
    n: usize,
    abs: f64,
    hits: usize,
    square: f64,
    bias: f64,
}

impl Cell {
    fn add(&mut self, e: f64) {
        self.n += 1;
        self.abs += e.abs();
        self.hits += usize::from(e.abs() <= 1.0);
        self.square += e * e;
        self.bias += e;
    }
}

struct Totals {
    n: usize,
    weeks: usize,
    cells: Vec<Cell>,
}
impl Totals {
    fn ix(&self, arm: usize, city: usize, lead: usize, week: usize) -> usize {
        ((arm * self.n + city) * 4 + lead) * self.weeks + week
    }

    fn compare(&self, arm: usize, lead: usize, group: std::ops::Range<usize>) -> Result<serde_json::Value> {
        let n = group.len() as f64;
        let mut weeks = vec![0.; self.weeks];
        let mut adjusted = weeks.clone();
        let mut cities = Vec::new();
        let (mut rows, mut mae, mut hit, mut rmse, mut bias) = (0, 0., 0., 0., 0.);
        let k = self.weeks as f64;
        for i in group {
            let get = |a| {
                let start = self.ix(a, i, lead, 0);
                &self.cells[start..start + self.weeks]
            };
            let abs = |a| get(a).iter().map(|c| c.abs).sum::<f64>();
            let (old, new) = (abs(0), abs(arm));
            ensure!(old > 0., "zero or absent reference loss");
            let ratio = new / old;
            let ct = get(arm).iter().map(|v| v.n).sum::<usize>();
            ensure!(ct > 0, "empty city");
            rows += ct;
            cities.push(100. * (1. - ratio));
            mae += new / ct as f64 / n;
            rmse += (get(arm).iter().map(|v| v.square).sum::<f64>() / ct as f64).sqrt() / n;
            bias += get(arm).iter().map(|v| v.bias).sum::<f64>() / ct as f64 / n;
            hit += get(arm).iter().map(|v| v.hits).sum::<usize>() as f64 / ct as f64 / n;
            for (j, (a, b)) in get(0).iter().zip(get(arm)).enumerate() {
                ensure!(a.n == b.n, "mask mismatch");
                weeks[j] += 100. * k * (a.abs - b.abs) / old / n;
                adjusted[j] += 100. * k * (ratio * a.abs - b.abs) / old / n;
            }
        }
        let gain = cities.iter().sum::<f64>() / n;
        let se = (adjusted.iter().map(|v| v.powi(2)).sum::<f64>() / k / (k - 1.)).sqrt();
        Ok(json!({"kept":rows, "gain":gain, "se":se, "by_city":cities,
                  "by_week":weeks,"mean_b":mae, "rmse":rmse, "bias":bias, "within_one":hit}))
    }
}

fn score(input: impl BufRead, calendar: &str) -> Result<serde_json::Value> {
    let (start, hours, arms) = match calendar {
        "reference" => (
            "2025-02-01",
            365 * 24,
            &["v3", "half", "new", "J0", "J1", "J2", "J3", "J1_placebo"][..],
        ),
        "trial" => (
            "2025-09-28",
            126 * 24,
            &["v3", "J3", "J1", "trees", "own", "published"][..],
        ),
        "flux" => (
            "2025-09-28",
            126 * 24,
            &[
                "lagged",
                "v3",
                "J1",
                "pilot",
                "full",
                "static",
                "magnitude",
                "old",
                "residual",
            ][..],
        ),
        "separation" => (
            "2025-09-28",
            126 * 24,
            &[
                "v3",
                "J3",
                "J1",
                "trees",
                "own",
                "published",
                "trees48",
                "own48",
                "published48",
                "network",
                "network48",
            ][..],
        ),
        _ => bail!("unknown calendar"),
    };
    let weeks = hours / WEEK;
    let mut rows = input.lines();
    let header = rows.next().context("empty file")??;
    ensure!(
        header == format!("city,hour,lead,truth,{}", arms.join(",")),
        "unexpected header"
    );
    let n = STATIONS.len();
    let mut table = Totals {
        n,
        weeks,
        cells: vec![Cell::default(); n * weeks * 4 * arms.len()],
    };
    let first = NaiveDate::parse_from_str(start, "%F")?.and_hms_opt(0, 0, 0).unwrap();
    let times: Vec<_> = (0..hours)
        .map(|h| (first + Duration::hours(h as i64)).format("%FT%H").to_string())
        .collect();
    let mut missing = vec![0usize; arms.len() + 1];
    let mut columns: Vec<Vec<f64>> = (0..=arms.len())
        .map(|_| Vec::with_capacity(n * weeks * WEEK * 3))
        .collect();
    for (city, station) in STATIONS.iter().enumerate() {
        for (h, t) in times.iter().enumerate() {
            let mut prior = None;
            for lead in 1..=3 {
                let line = rows.next().context("truncated panel")??;
                let mut cols = line.split(',');
                ensure!(
                    cols.next() == Some(station.slug)
                        && cols.next() == Some(t.as_str())
                        && cols.next().context("missing lead")?.parse::<usize>()? == lead,
                    "incorrect, repeated or missing key at {} {t} {lead}",
                    station.slug
                );
                let values = cols
                    .map(|v| {
                        if calendar == "flux" {
                            v.parse::<f64>()
                        } else {
                            v.parse::<f32>().map(f64::from)
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(
                    values.len() == arms.len() + 1 && values.iter().all(|v| !v.is_infinite()),
                    "bad row at {t}"
                );
                let truth = values[0];
                if let Some(value) = prior {
                    ensure!(value == truth.to_bits(), "lead-dependent truth at {t}");
                }
                prior = Some(truth.to_bits());
                for (v, count) in values.iter().zip(&mut missing) {
                    *count += usize::from(v.is_nan());
                }
                if h / WEEK >= weeks {
                    continue;
                }
                for (col, &v) in columns.iter_mut().zip(&values) {
                    col.push(v);
                }
                if values.iter().any(|v| v.is_nan()) {
                    continue;
                }
                for (a, &value) in values[1..].iter().enumerate() {
                    for l in [0, lead] {
                        let at = table.ix(a, city, l, h / WEEK);
                        table.cells[at].add(value - truth);
                    }
                }
            }
        }
    }
    ensure!(rows.next().is_none(), "trailing extra rows");
    let mut result = json!({"weeks":weeks, "tail":hours%WEEK, "missing":missing});
    for (a, name) in arms.iter().enumerate() {
        for (key, group) in [("all", 0..n), ("br", 0..4), ("other", 4..n)] {
            let results = (0..=3)
                .map(|lead| table.compare(a, lead, group.clone()))
                .collect::<Result<Vec<_>>>()?;
            result[*name][key] = json!(results);
        }
    }
    // Keep the registered common-row score, but no missing third arm can alter
    // the eligibility of the separate comparisons to v3 or to J1.
    let start = first.and_utc().timestamp().div_euclid(3600);
    let key = |k: usize| Key {
        station: k / (weeks * WEEK * 3),
        valid: start + ((k / 3) % (weeks * WEEK)) as i64,
        lead: k % 3 + 1,
    };
    let maybe = |v: f64| v.is_finite().then_some(v);
    let references = if calendar == "flux" {
        &["lagged", "v3", "J1", "pilot"][..]
    } else if calendar == "separation" {
        &["v3", "J1", "published", "own", "network"][..]
    } else {
        &["v3", "J1"][..]
    };
    for &fixed in references {
        let j = arms.iter().position(|v| *v == fixed).context("absent reference")? + 1;
        let plan = Plan::new(
            start,
            weeks,
            n,
            columns[0]
                .iter()
                .enumerate()
                .map(|(k, &y)| Target {
                    key: key(k),
                    observed: maybe(y),
                    reference: maybe(columns[j][k]),
                })
                .collect(),
        )?;
        for (a, &name) in arms.iter().enumerate() {
            let check = plan.compare(columns[a + 1].iter().enumerate().map(|(k, &v)| Prediction {
                key: key(k),
                temperature: maybe(v),
            }))?;
            let mut record = serde_json::to_value(&check)?;
            record["complete"] = json!(check.require_complete().is_ok());
            result["scheduled"][fixed][name] = record;
        }
    }
    Ok(result)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        args.len() == 4,
        "paired reference|trial|separation|flux input.csv output.json"
    );
    let out = score(BufReader::new(File::open(&args[2])?), &args[1])?;
    let mut file = File::create_new(&args[3])?;
    writeln!(file, "{}", serde_json::to_string_pretty(&out)?)?;
    file.sync_all()?;
    let (challenger, base) = if args[1] == "flux" {
        ("full", "lagged")
    } else {
        ("J1", "v3")
    };
    println!(
        "{challenger} vs {base} {}% in {} weeks, {} paired rows",
        out[challenger]["all"][0]["gain"], out["weeks"], out[challenger]["all"][0]["kept"]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const HEADER: &str = "city,hour,lead,truth,v3,J3,J1,trees,own,published\n";
    #[test]
    fn rejects_inconsistent_truth_and_duplicate_rows_and_nonfinite_data() {
        let first = "sao_paulo,2025-09-28T00,1,19,18,18,18,18,18,18\n";
        for (second, error) in [
            (first, "incorrect"),
            ("sao_paulo,2025-09-28T00,2,20,18,18,18,18,18,18\n", "lead-dependent"),
            ("sao_paulo,2025-09-28T00,2,19,inf,18,18,18,18,18\n", "bad row"),
            ("", "truncated"),
        ] {
            let data = format!("{HEADER}{first}{second}");
            assert!(score(data.as_bytes(), "trial").unwrap_err().to_string().contains(error));
        }
    }
}
