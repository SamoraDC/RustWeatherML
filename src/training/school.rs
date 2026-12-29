//! The lessons of the shared networks.
//!
//! Most of them come from the pool, some hundred stations far from our cities that show the network how stations differ
//! from each other. Our own cities add what a forecast one, two or three days old looks like.

use super::network::{newborn, teach, Course, Diary, Shelf, SLOTS};
pub use crate::models::master::Scales;
use crate::{
    clock::{date_start, Hour},
    data::LEADS,
    features::raw::{self, Raw},
    models::master::Master,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

/// Days before the end of the lessons that are left out, so that no lesson touches the days that will be judged.
const EMBARGO: Hour = 7 * 24;

/// Diaries of the same days, one after the other. Every training reads the same copy.
pub struct Lessons {
    /// Midnight UTC of the first day.
    first: Hour,
    days: usize,
    delay: usize,
    /// Per diary. How many initial slots require one extra day of delay.
    delayed_slots: Vec<usize>,
    /// Hours of extra embargo for a teaching set with retrospective station quality control.
    guard: Hour,
    /// `[diary][day][slot][input]`
    rows: Vec<f32>,
    /// `[diary][day][slot]`
    target: Vec<f32>,
}

impl Lessons {
    /// The days before midnight `until` of every diary.
    pub fn before(&self, until: Hour) -> Vec<Diary<'_>> {
        let (cells, inputs) = (self.days * SLOTS, self.rows.len() / self.target.len());
        let read = SLOTS
            * (until - self.first - self.guard)
                .div_euclid(24)
                .clamp(0, self.days as Hour) as usize;
        let rows = self
            .rows
            .chunks_exact(cells * inputs)
            .map(|rows| &rows[..read * inputs]);
        let targets = self.target.chunks_exact(cells).map(|target| &target[..read]);
        assert_eq!(self.delayed_slots.len(), self.target.len() / cells);
        rows.zip(targets)
            .zip(&self.delayed_slots)
            .map(|((rows, target), &delayed_slots)| Diary {
                delayed_slots,
                rows,
                target,
                delay: self.delay,
            })
            .collect()
    }
}

/// First line of the pool file. Little-endian `i16` follow: the inputs `[station][day][slot][input]` in thousandths of a
/// standard deviation, then the targets `[station][day][slot]` in thousandths of the unit, the smallest number standing
/// for a silent station.
#[derive(Deserialize)]
struct Head {
    inputs: Vec<String>,
    mean: Vec<Option<f32>>,
    scale: Vec<Option<f32>>,
    unit: f64,
    stations: usize,
    days: usize,
    /// First day, `YYYY-MM-DD`.
    first: String,
    #[serde(default)]
    separation: Option<super::distant::Separation>,
}

/// The far stations. Their forecasts are at most six hours old.
pub struct Pool {
    pub scales: Scales,
    pub lessons: Lessons,
}

impl Pool {
    pub fn check_separated(&self) -> Result<()> {
        let l = &self.lessons;
        ensure!(
            l.guard == super::distant::GUARD && l.days == super::distant::DAYS && l.delay == 3,
            "expected a separately rebuilt teaching set"
        );
        Ok(())
    }

    pub fn check_open(&self) -> Result<()> {
        let l = &self.lessons;
        ensure!(
            l.guard == 0
                && l.first == date_start(super::open::START.parse()?)
                && l.days == 731
                && l.target.len() == 506 * 731 * SLOTS,
            "expected the isolated 506 station open pool"
        );
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        Self::read(path, None)
    }
    /// The pinned H48 file is specific to the current open study. A new source
    /// needs its own dated and independently checked eligibility record.
    pub fn load_separated(path: &Path) -> Result<Self> {
        let pool = Self::read(
            path,
            Some("aba9175a91c4ee5ac4ddfdd29fa2d268b629bf15f11c23ff59376714fe4515db"),
        )?;
        pool.check_separated()?;
        Ok(pool)
    }
    fn read(path: &Path, expected: Option<&str>) -> Result<Self> {
        let mut file = BufReader::new(File::open(path).with_context(|| format!("opening {}", path.display()))?);
        let mut line = String::new();
        Read::by_ref(&mut file).take(1 << 20).read_line(&mut line)?;
        ensure!(line.ends_with('\n'), "missing or oversized teaching header");
        let mut digest = expected.map(|_| ring::digest::Context::new(&ring::digest::SHA256));
        if let Some(c) = &mut digest {
            c.update(line.as_bytes());
        }
        let Head {
            inputs,
            mean,
            scale,
            unit,
            stations,
            days,
            first,
            separation,
        } = serde_json::from_str(&line.replace("NaN", "null"))?;
        if let Some(audit) = &separation {
            audit.validate(&first, days, stations)?;
        }
        // The historical Python exporter used NaN for BOTH statistics of the AIFS anomaly.
        // It was absent throughout the normalization period. Accept only that specific pair
        // and only with zero training bytes in the corresponding column (verified below).
        let mut inactive = None;
        ensure!(
            mean.len() == inputs.len() && scale.len() == inputs.len(),
            "pool column count"
        );
        let (mut mean, mut scale): (Vec<f32>, Vec<f32>) = mean
            .into_iter()
            .zip(scale)
            .enumerate()
            .map(|(j, pair)| match pair {
                (Some(m), Some(s)) if m.is_finite() && s.is_finite() && s > 0. => Ok((m, s)),
                (None, None) if inputs[j] == "d_ecmwf_aifs025_single" => {
                    inactive = Some(j);
                    Ok((0., 0.))
                }
                _ => anyhow::bail!("invalid normalization of {}", inputs[j]),
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        // The age of the forecast, the last input, is the same all over the pool and therefore not in the file.
        let names = raw::names();
        ensure!(
            inputs == names[..names.len() - 1],
            "the pool was written with different features"
        );
        ensure!(unit.is_finite() && unit > 0., "invalid pool normalization");
        ensure!(
            (1..=1024).contains(&stations) && (1..=731).contains(&days),
            "invalid open pool dimensions"
        );
        let bytes = (stations * days * SLOTS * 2 * raw::N) as u64 + line.len() as u64;
        ensure!(file.get_ref().metadata()?.len() == bytes, "invalid pool length");
        mean.push(0.0);
        scale.push(1.0);
        let cells = stations * days * SLOTS;
        let mut next = |bytes: &mut [u8]| -> Result<Vec<Option<f32>>> {
            file.read_exact(bytes)?;
            if let Some(c) = &mut digest {
                c.update(bytes);
            }
            let numbers = bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b));
            Ok(numbers
                .map(|v| (v != i16::MIN).then(|| f32::from(v) / 1000.0))
                .collect())
        };
        let mut rows = Vec::with_capacity(cells * raw::N);
        let mut row = vec![0; 2 * inputs.len()];
        for _ in 0..cells {
            let x = next(&mut row)?;
            if let Some(j) = inactive {
                ensure!(x[j] == Some(0.), "nonzero inactive column in pool");
            }
            rows.extend(x.into_iter().map(Option::unwrap_or_default).chain([0.0]));
        }
        if let Some(j) = inactive {
            eprintln!(
                "Inactive at normalization cutoff, verified {cells} zero cells: {}",
                inputs[j]
            );
        }
        let target = next(&mut vec![0; 2 * cells])?
            .into_iter()
            .map(|t| t.unwrap_or(f32::NAN))
            .collect();
        if let (Some(digest), Some(expected)) = (digest, expected) {
            let checksum: String = digest.finish().as_ref().iter().map(|x| format!("{x:02x}")).collect();
            ensure!(checksum == expected, "changed teaching file");
        }
        let lessons = Lessons {
            first: date_start(first.parse()?),
            days,
            delay: if separation.is_some() { 3 } else { 2 },
            delayed_slots: vec![0; stations],
            guard: if separation.is_some() { super::distant::GUARD } else { 0 },
            rows,
            target,
        };
        Ok(Self {
            scales: Scales { mean, scale, unit },
            lessons,
        })
    }
}

/// The lessons of our cities, `[lead]`: three diaries of each city, because one hour in three is read and each diary
/// starts at another one.
pub fn lessons(scales: &Scales, cities: &[Raw]) -> Vec<Lessons> {
    let (first, days) = cities
        .first()
        .map_or((0, 0), |raw| (raw.series().start, raw.series().len() / 24));
    let same = |raw: &Raw| raw.series().start == first && raw.series().len() / 24 == days;
    assert!(cities.iter().all(same), "all cities cover the same days");
    let of = |lead: usize| {
        let cells = 3 * cities.len() * days * SLOTS;
        let (mut rows, mut target) = (Vec::with_capacity(cells * raw::N), Vec::with_capacity(cells));
        let mut delayed_slots = Vec::with_capacity(3 * cities.len());
        for (raw, phase) in cities.iter().flat_map(|raw| (0..3).map(move |phase| (raw, phase))) {
            // At hour h the previous UTC day ended h+1 hourly ticks
            // earlier. The equality case is already available.
            let lag = raw.series().report_delay();
            delayed_slots.push(lag.saturating_sub(phase + 1).div_ceil(3));
            for i in (0..days * SLOTS).map(|slot| 3 * slot + phase) {
                match raw.row(i, lead) {
                    Some(row) => rows.extend(scales.apply(&row)),
                    None => rows.extend([0.0; raw::N]),
                }
                target.push(raw.error(i, lead) / scales.unit as f32);
            }
        }
        Lessons {
            first,
            days,
            delay: lead + 2,
            delayed_slots,
            guard: 0,
            rows,
            target,
        }
    };
    (0..LEADS).map(of).collect()
}

/// Lessons in one step: from the pool, and from our cities for each age of the forecast.
pub const POOL: usize = 48;
pub const CITIES: usize = 4;
/// Steps of a whole training, and the learning rate after the warm-up.
pub const STEPS: usize = 1800;
const RATE: f32 = 2e-3;
/// To be raised when the way of teaching changes, so that networks taught in the old way are not found again.
// v4 changes the Gaussian CRPS gradient in the tails. Never resume
// an earlier recipe as though that change had already been applied.
const RECIPE: u64 = 4;

/// Teaches the network `start` with everything from before `until`. Every step reads some diaries of each kind of
/// lessons, which must have been scaled like the inputs of the network. The seed decides which, and in which order.
pub fn train(
    lessons: &[(&Lessons, usize)],
    start: &Master,
    seed: u64,
    until: Hour,
    steps: usize,
    threads: usize,
) -> Master {
    let course = Course {
        steps,
        rate: RATE,
        seed,
        threads,
    };
    start.with(teach(&shelves(lessons, until), start.numbers().to_vec(), &course))
}

/// Identity of the data actually read, including boundaries, order and
/// timing of each diary. Excluded rows must not change the digest.
pub fn fingerprint(lessons: &[(&Lessons, usize)], start: &Master, seed: u64, until: Hour, steps: usize) -> String {
    use ring::digest::{Context as Hash, SHA256};
    fn floats(h: &mut Hash, v: &[f32]) {
        h.update(&(v.len() as u64).to_le_bytes());
        let mut buf = [0; 4 * 2048];
        for chunk in v.chunks(2048) {
            for (out, n) in buf.chunks_exact_mut(4).zip(chunk) {
                out.copy_from_slice(&n.to_le_bytes());
            }
            h.update(&buf[..4 * chunk.len()]);
        }
    }
    let mut hash = Hash::new(&SHA256);
    hash.update(b"RustWeatherML network lessons\0");
    for n in [
        RECIPE,
        seed,
        steps as u64,
        until as u64,
        start.scales.unit.to_bits(),
        u64::from(RATE.to_bits()),
        start.inputs.len() as u64,
        lessons.len() as u64,
    ] {
        hash.update(&n.to_le_bytes());
    }
    for name in &start.inputs {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
    }
    floats(&mut hash, &start.scales.mean);
    floats(&mut hash, &start.scales.scale);
    floats(&mut hash, start.numbers());
    for Shelf { diaries, read } in shelves(lessons, until) {
        hash.update(&(read as u64).to_le_bytes());
        hash.update(&(diaries.len() as u64).to_le_bytes());
        for diary in diaries {
            hash.update(&(diary.delay as u64).to_le_bytes());
            hash.update(&(diary.delayed_slots as u64).to_le_bytes());
            floats(&mut hash, diary.rows);
            floats(&mut hash, diary.target);
        }
    }
    hash.finish().as_ref().iter().map(|x| format!("{x:02x}")).collect()
}

/// A cache is an optimization for local research. Detect stale, swapped
/// or accidentally modified files. This is not a signature or attestation.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    recipe: u64,
    training: String,
    network: Master,
    digest: String,
}

pub fn save_checkpoint(mark: &str, network: &Master) -> Result<Vec<u8>> {
    ensure!(network.valid(&raw::names()), "invalid checkpoint weights");
    ensure!(
        mark.len() == 64 && mark.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "invalid training digest"
    );
    let contents = serde_json::to_vec(&(RECIPE, mark, network))?;
    let digest = crate::production::release::sha256(&contents);
    Ok(serde_json::to_vec(&Checkpoint {
        recipe: RECIPE,
        training: mark.to_string(),
        network: network.clone(),
        digest,
    })?)
}

pub fn restore_checkpoint(bytes: &[u8], mark: &str, initial: &Master) -> Result<Master> {
    let c: Checkpoint = serde_json::from_slice(bytes)?;
    ensure!(
        c.recipe == RECIPE && c.training == mark,
        "incompatible training data or recipe"
    );
    ensure!(
        c.network.scales == initial.scales && c.network.inputs == initial.inputs,
        "incompatible normalization"
    );
    ensure!(
        save_checkpoint(mark, &c.network)? == bytes,
        "changed or incomplete network file"
    );
    Ok(c.network)
}

fn shelves<'a>(lessons: &[(&'a Lessons, usize)], until: Hour) -> Vec<Shelf<'a>> {
    lessons
        .iter()
        .map(|(lessons, read)| Shelf {
            diaries: lessons.before(until - EMBARGO),
            read: *read,
        })
        .collect()
}

/// Networks that have learned nothing yet.
pub fn newborns(scales: &Scales, count: u64) -> Vec<Master> {
    (1..=count)
        .map(|seed| Master::new(raw::names(), scales.clone(), newborn(raw::N, seed)))
        .collect()
}

#[cfg(test)]
mod teaching_cutoff {
    use super::*;
    #[test]
    fn an_extra_two_days_are_held_back_in_the_new_teaching_set() {
        let mut study = Lessons {
            first: 24,
            days: 6,
            delay: 3,
            delayed_slots: vec![0],
            guard: 48,
            rows: vec![0.; 6 * SLOTS * raw::N],
            target: vec![0.; 6 * SLOTS],
        };
        assert_eq!(study.before(24 + 2 * 24)[0].target.len(), 0);
        assert_eq!(study.before(24 + 5 * 24)[0].target.len(), 3 * SLOTS);
        study.guard = 0;
        assert_eq!(study.before(24 + 5 * 24)[0].target.len(), 5 * SLOTS);
    }
}
