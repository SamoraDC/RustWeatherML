//! One-shot, isolated preparation of open auxiliary teaching data. No downloads.
use anyhow::Result;
use rust_weather_ml::training::{distant, school::Pool};
use std::path::Path;

fn main() -> Result<()> {
    distant::prepare()?;
    let pool = Pool::load(Path::new(distant::OUTPUT))?;
    pool.check_separated()?;
    Ok(())
}
