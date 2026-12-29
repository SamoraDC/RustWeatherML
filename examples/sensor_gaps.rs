//! No imputation. Bound the mean advantage of the same forecasts
//! over a full schedule when the thermometer is missing on some hours.
use anyhow::{bail, ensure, Context, Result};
use chrono::{NaiveDate, TimeDelta};
use rust_weather_ml::{stations::STATIONS, training::outputs};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    env,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};
const START: &str = "city,hour,lead,truth,";
type Triple = [f64; 3];

#[derive(Default, Clone, Copy, Debug, Serialize)]
struct Report {
    hours: usize,
    observed: usize,
    gain: f64,
    missing_min: f64,
    missing_max: f64,
    separate_max: f64,
    low: f64,
    high: f64,
    stressed_low: f64,
    stressed_high: f64,
}

fn at(a: Triple, b: Triple, t: f64) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(p, q)| (p - t).abs() - (q - t).abs())
        .sum::<f64>()
        / 3.
}

/// Continuous affine between knots and constant beyond the two outermost
/// knots, since the two sides have the same number of predictions.
fn interval(a: Triple, b: Triple, sensor: Option<f64>) -> [f64; 2] {
    let (lo, hi) = match sensor {
        Some(y) => (y - 0.5, y + 0.5),
        None => (f64::NEG_INFINITY, f64::INFINITY),
    };
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for y in a.into_iter().chain(b).chain([lo, hi]) {
        if y.is_finite() && y >= lo && y <= hi {
            let v = at(a, b, y);
            low = low.min(v);
            high = high.max(v);
        }
    }
    [low, high]
}

impl Report {
    fn add(&mut self, a: Triple, b: Triple, truth: f64) -> Result<()> {
        ensure!(a.into_iter().chain(b).all(|t| t.is_finite()), "missing fixed forecast");
        let obs = truth.is_finite().then_some(truth);
        let [low, high] = interval(a, b, obs);
        ensure!(low.is_finite() && high.is_finite() && low <= high);
        self.hours += 1;
        self.stressed_low += low;
        self.stressed_high += high;
        if let Some(y) = obs {
            let value = at(a, b, y);
            ensure!(low <= value + 1e-10 && value <= high + 1e-10);
            self.observed += 1;
            self.gain += value;
            self.low += value;
            self.high += value;
        } else {
            let bound = a.into_iter().zip(b).map(|(p, q)| (p - q).abs()).sum::<f64>() / 3.;
            ensure!(truth.is_nan() && -bound <= low + 1e-10 && high <= bound + 1e-10);
            self.missing_min += low;
            self.missing_max += high;
            self.separate_max += bound;
            self.low += low;
            self.high += high;
        }
        Ok(())
    }
    fn mean(mut self) -> Result<Self> {
        ensure!(self.observed > 0);
        self.gain /= self.observed as f64;
        for x in [
            &mut self.missing_min,
            &mut self.missing_max,
            &mut self.separate_max,
            &mut self.low,
            &mut self.high,
            &mut self.stressed_low,
            &mut self.stressed_high,
        ] {
            *x /= self.hours as f64;
        }
        Ok(self)
    }
}

#[derive(Serialize)]
struct Comparison {
    by_city: BTreeMap<String, Report>,
    all: Report,
    br: Report,
}

fn mean(v: &[Report]) -> Result<Report> {
    ensure!(!v.is_empty() && v.iter().all(|x| x.hours == v[0].hours));
    let mut out = Report::default();
    let n = v.len() as f64;
    for x in v {
        out.hours += x.hours;
        out.observed += x.observed;
        out.gain += x.gain / n;
        out.missing_min += x.missing_min / n;
        out.missing_max += x.missing_max / n;
        out.separate_max += x.separate_max / n;
        out.low += x.low / n;
        out.high += x.high / n;
        out.stressed_low += x.stressed_low / n;
        out.stressed_high += x.stressed_high / n;
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = env::args().collect::<Vec<_>>();
    ensure!(
        a.len() == 4,
        "sensor_gaps legacy|native|separated|both|flux input.csv output.json"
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

    let mut reports = vec![vec![Report::default(); STATIONS.len()]; wanted.len()];
    for (i, station) in STATIONS.iter().enumerate() {
        for (j, hour) in stamps.iter().enumerate() {
            let mut left = vec![[0.; 3]; wanted.len()];
            let mut right = [0.; 3];
            let mut truth = [0.; 3];
            for lead in 0..3 {
                let line = input.next().context("truncated calendar")??;
                let f = line.split(',').collect::<Vec<_>>();
                ensure!(
                    f.len() == fields.len()
                        && f[0] == station.slug
                        && f[1] == hour
                        && f[2].parse::<usize>()? == lead + 1,
                    "wrong key"
                );
                let read = |col: usize| -> Result<f64> {
                    let v = if a[1] == "flux" {
                        f[col].parse::<f64>()?
                    } else {
                        f64::from(f[col].parse::<f32>()?)
                    };
                    ensure!(!v.is_infinite());
                    Ok(v)
                };
                truth[lead] = read(3)?;
                right[lead] = read(forecast)?;
                for (arr, &col) in left.iter_mut().zip(&wanted) {
                    arr[lead] = read(col)?;
                }
            }
            ensure!(
                truth.iter().all(|y| y.to_bits() == truth[0].to_bits()),
                "inconsistent observations"
            );
            if j < hours / 168 * 168 {
                for (rows, v) in reports.iter_mut().zip(left) {
                    rows[i].add(v, right, truth[0])?;
                }
            }
        }
    }
    ensure!(input.next().is_none(), "unscheduled record");
    let mut result = BTreeMap::new();
    for (label, rows) in comparisons.iter().zip(reports) {
        let cities = rows.into_iter().map(Report::mean).collect::<Result<Vec<_>>>()?;
        let all = mean(&cities)?;
        let br = mean(&cities[..4])?;
        let by_city = STATIONS
            .iter()
            .zip(cities)
            .map(|(s, r)| (s.slug.to_owned(), r))
            .collect();
        println!(
            "{} vs {label}: {:.7} [{:.7}, {:.7}] missing {} of {}",
            challenger,
            all.gain,
            all.low,
            all.high,
            all.hours - all.observed,
            all.hours
        );
        result.insert(label, Comparison { by_city, all, br });
    }
    outputs::write_once(Path::new(&a[3]), &serde_json::to_vec_pretty(&result)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opposing_leads_and_swapped_roles() {
        let a = [19., 21., 20.];
        let b = [21., 19., 20.];
        assert_eq!(interval(a, b, None), [0., 0.]);
        let c = [17., 18., 21.];
        let [l, h] = interval(c, b, None);
        let [ll, hh] = interval(b, c, None);
        assert!(h > l);
        assert_eq!((ll, hh), (-h, -l));
        assert_eq!(at(c, b, -120.), at(c, b, 17.));
        assert_eq!(at(c, b, 200.), at(c, b, 21.));
    }
    #[test]
    fn same_average_when_all_readings_are_present() {
        let mut x = Report::default();
        for t in [0., 1., -1., 2., 6.] {
            x.add([0., 1., 2.], [2., -1., 2.], t).unwrap();
        }
        let r = x.mean().unwrap();
        assert_eq!(r.gain, r.low);
        assert_eq!(r.gain, r.high);
        assert_eq!(r.observed, r.hours);
        assert!(x.add([f64::NAN; 3], [0.; 3], f64::NAN).is_err());
    }
}
