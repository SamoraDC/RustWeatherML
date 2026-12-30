//! A rectangular replay, including holes. Only used for the offline study.
//! Length, start, city order and lead count are checked before loading any forecast.
use super::{outputs::write_once, Forecasts};
use crate::{
    clock::Hour,
    data::{CitySeries, LEADS},
    stations::STATIONS,
};
use anyhow::{ensure, Context, Result};
use std::{fs, path::Path};

fn header(start: Hour, n: usize) -> Vec<u8> {
    let mut v = b"RWM-TREES-1\n".to_vec();
    v.extend_from_slice(format!("{start} {n} {LEADS}\n").as_bytes());
    for s in &STATIONS {
        v.extend_from_slice(s.slug.as_bytes());
        v.push(b'\n');
    }
    v
}

pub fn save(path: &Path, cities: &[CitySeries], predictions: &Forecasts) -> Result<()> {
    ensure!(
        cities.len() == STATIONS.len() && predictions.len() == cities.len(),
        "incomplete forecast set"
    );
    let first = &cities[0];
    let mut bytes = header(first.start, first.len());
    for (c, rows) in cities.iter().zip(predictions) {
        ensure!(
            c.start == first.start && c.len() == first.len() && rows.len() == c.len(),
            "inconsistent temperature grid"
        );
        for row in rows {
            for v in row {
                ensure!(!v.is_infinite(), "infinite prediction");
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    write_once(path, &bytes)
}

pub fn load(path: &Path, start: Hour, n: usize) -> Result<Forecasts> {
    unpack(&fs::read(path)?, start, n)
}

fn unpack(bytes: &[u8], start: Hour, n: usize) -> Result<Forecasts> {
    let rows = bytes
        .strip_prefix(header(start, n).as_slice())
        .context("incompatible forecast grid")?;
    let m = n.checked_mul(STATIONS.len() * LEADS * 4).context("grid too large")?;
    ensure!(n > 0 && rows.len() == m, "unexpected-size forecast panel");
    let mut nums = rows.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap()));
    let mut out = vec![vec![[0.; LEADS]; n]; STATIONS.len()];
    for row in out.iter_mut().flatten() {
        for value in row {
            *value = nums.next().unwrap();
            ensure!(!value.is_infinite(), "infinite prediction");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panel_preserves_holes_and_rejects_wrong_calendar() {
        let mut v = header(-10, 1);
        for _ in &STATIONS {
            for x in [1., f32::NAN, -5.] {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        let f = unpack(&v, -10, 1).unwrap();
        assert_eq!(f[0][0][2], -5.);
        assert!(f[1][0][1].is_nan());
        assert!(unpack(&v, -9, 1).is_err());
        assert!(unpack(&v, -10, 2).is_err());
        assert!(unpack(&v[..v.len() - 1], -10, 1).is_err());
        v.extend_from_slice(b"junk");
        assert!(unpack(&v, -10, 1).is_err());
    }
}
