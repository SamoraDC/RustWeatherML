//! Verify score differences under a shared thermometer interval.
//! Canonical order in stdin is station index, valid hour, model horizon.
//! The resulting ranges are deterministic stress tests, not uncertainty intervals.
use anyhow::{ensure, Context, Result};
use rust_weather_ml::{
    evaluation::uncertainty::{compare, Pair},
    stations::STATIONS,
};
use std::io::{self, BufRead};

#[derive(Clone, Copy, Default)]
struct City {
    rows: usize,
    distinct: usize,
    sums: [[f64; 4]; 3],
}
impl City {
    fn observation(&mut self, y: f64, r: f64, pairs: &[Pair]) -> Result<()> {
        let next = compare(y, r, 1., pairs).context("invalid pair")?;
        self.rows += pairs.len();
        self.distinct += 1;
        for (row, range) in self.sums.iter_mut().zip([next.absolute, next.squared, next.hits]) {
            for (x, delta) in row.iter_mut().zip(range.values()) {
                *x += delta;
            }
        }
        Ok(())
    }
}
fn measure(lines: impl BufRead, radius: f64, n: usize) -> Result<Vec<City>> {
    let mut totals = vec![City::default(); n];
    let mut group = Vec::with_capacity(6);
    let mut last: Option<(usize, i64, u8)> = None;
    let mut y = 0.;
    for line in lines.lines() {
        let value = line?;
        let mut cells = value.split(',');
        let mut take = || cells.next().context("short record");
        let site = take()?.parse::<usize>()?;
        let hour = take()?.parse::<i64>()?;
        let lead = take()?.parse::<u8>()?;
        let report = take()?.parse::<f64>()?;
        let reference = take()?.parse::<f64>()?;
        let candidate = take()?.parse::<f64>()?;
        ensure!(
            cells.next().is_none() && site < n && (1..=6).contains(&lead),
            "invalid key or extra fields"
        );
        let key = (site, hour, lead);
        if let Some((i, t, h)) = last {
            ensure!((i, t, h) < key, "duplicate or unordered case");
            if (i, t) == (site, hour) {
                ensure!(y == report, "inconsistent readings for one hour");
            } else {
                totals[i].observation(y, radius, &group)?;
                group.clear();
            }
        }
        last = Some(key);
        y = report;
        group.push(Pair { reference, candidate });
    }
    let (i, _, _) = last.context("empty study")?;
    totals[i].observation(y, radius, &group)?;
    ensure!(totals.iter().all(|c| c.rows > 0), "empty station");
    Ok(totals)
}
fn main() -> Result<()> {
    let radius = std::env::args().nth(1).context("thermometer radius")?.parse::<f64>()?;
    for (site, city) in measure(io::stdin().lock(), radius, STATIONS.len())?.iter().enumerate() {
        print!("{site},{},{}", city.distinct, city.rows);
        for total in city.sums.iter().flatten() {
            print!(",{:.17}", total / city.rows as f64);
        }
        println!();
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_case_requires_an_identical_key_and_report() {
        let a = "0,5,1,10,9,11\n";
        for b in [a, "0,5,2,11,11,9\n", "0,4,2,10,11,9\n", "0,5,2,10,11,NaN\n"] {
            assert!(measure(format!("{a}{b}").as_bytes(), 0.5, 1).is_err());
        }
        let out = measure(format!("{a}0,5,2,10,11,9\n").as_bytes(), 0.5, 1).unwrap();
        assert_eq!((out[0].rows, out[0].distinct), (2, 1));
        assert_eq!(out[0].sums, [[0.; 4]; 3]);
    }
}
