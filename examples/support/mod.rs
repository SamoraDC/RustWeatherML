//! Strict reader for historical J1 anchors in the physically separated year.
use anyhow::{ensure, Context, Result};
use rust_weather_ml::{
    clock::{date_start, to_utc},
    data::{CitySeries, LEADS},
    stations::STATIONS,
};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};
pub const HOURS: usize = 365 * 24;
pub const OFFSET: usize = 366 * 24;
pub const OCT: usize = (365 - 123) * 24;
pub const FIT: usize = OCT - 7 * 24;

pub fn reference(cities: &[CitySeries]) -> Result<Vec<Vec<[f32; LEADS]>>> {
    let dir = Path::new("data/cache/r35/reference.csv");
    let first = date_start("2025-02-01".parse()?);
    let mut lines = BufReader::new(File::open(dir)?).lines();
    ensure!(
        lines.next().context("missing header")?? == "city,hour,lead,truth,v3,half,new,J0,J1,J2,J3,J1_placebo",
        "wrong header"
    );
    ensure!(cities.len() == STATIONS.len());
    let times: Vec<_> = (0..HOURS)
        .map(|t| to_utc(first + t as i64).format("%FT%H").to_string())
        .collect();
    let mut out = Vec::new();
    for (city, station) in cities.iter().zip(&STATIONS) {
        ensure!(
            city.hour(OFFSET) == first && city.len() == OFFSET + HOURS,
            "calendar mismatch"
        );
        let mut a = vec![[f32::NAN; LEADS]; HOURS];
        for (t, h) in times.iter().enumerate() {
            for l in 0..LEADS {
                let row = lines.next().context("truncated panel")??;
                let fields: Vec<_> = row.split(',').collect();
                ensure!(
                    fields.len() == 12
                        && fields[0] == station.slug
                        && fields[1] == h
                        && fields[2].parse::<usize>()? == l + 1,
                    "malformed reference key"
                );
                let y = fields[3].parse::<f32>()?;
                let v = city.obs[OFFSET + t].temp;
                ensure!(y == v || (y.is_nan() && v.is_nan()), "truth mismatch");
                a[t][l] = fields[8].parse()?;
                ensure!(a[t][l].is_finite(), "missing J1");
            }
        }
        out.push(a);
    }
    ensure!(lines.next().is_none(), "trailing data");
    Ok(out)
}

/// Placebo only, same city, calendar month, hour of day and split.
#[allow(dead_code)] // Some examples use just the common reference reader.
pub fn rotation(first: i64) -> Vec<usize> {
    use chrono::Datelike;
    let mut ix: Vec<_> = (0..HOURS).collect();
    let mut start = 0;
    while start < HOURS {
        let mut stop = start + 24;
        while stop < HOURS
            && ![FIT, OCT].contains(&stop)
            && to_utc(first + stop as i64).month() == to_utc(first + start as i64).month()
        {
            stop += 24;
        }
        for (i, v) in ix.iter_mut().enumerate().take(stop).skip(start) {
            *v = start + (i - start + 13 * 24) % (stop - start);
        }
        start = stop;
    }
    ix
}
