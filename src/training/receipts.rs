//! Receipt-bound replays of the operational input reader. This local research
//! path is independent of model weights and contains no choice of a winner.
//! The time is the end of a download, never inferred from forecast lead.
//! A receipt does not prove when an upstream run was first published.
use super::outputs;
use crate::{
    clock::hour_of,
    data::{http::Http, observations::Sky},
    production::{
        forecast::Inputs,
        live::{from_responses, Responses},
        release::sha256,
    },
    stations::STATIONS,
};
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};

const MAX_BODY: u64 = 256 << 20;
const FOLDER: &str = "data/cache/receipts";
const MANIFEST: &str = "manifest.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Event {
    request_sha256: String,
    requested_ns: i64,
    completed_ns: i64,
    response: Option<Body>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    format: u32,
    start_ns: i64,
    cutoff_ns: i64,
    grid_sha256: String,
    events: Vec<Event>,
}
fn valid_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl Record {
    fn validate_as_of(&self, latest: i64) -> Result<()> {
        self.validate()?;
        ensure!(self.cutoff_ns <= latest, "receipt window has not closed");
        Ok(())
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.format == 1 && !self.events.is_empty() && self.events.len() <= 128,
            "unsupported record"
        );
        ensure!(
            self.start_ns > 0
                && self.start_ns <= self.cutoff_ns
                && hour_of(utc(self.start_ns)) == hour_of(utc(self.cutoff_ns)),
            "invalid issue window"
        );
        ensure!(valid_hash(&self.grid_sha256), "invalid input digest");
        ensure!(
            self.events
                .windows(2)
                .all(|w| w[0].request_sha256 < w[1].request_sha256),
            "duplicate or unordered requests"
        );
        ensure!(self.events.iter().any(|e| e.response.is_some()), "all sources missing");
        for e in &self.events {
            ensure!(valid_hash(&e.request_sha256), "invalid request digest");
            ensure!(
                self.start_ns <= e.requested_ns && e.requested_ns <= e.completed_ns && e.completed_ns <= self.cutoff_ns,
                "out-of-order or late source"
            );
            if let Some(body) = &e.response {
                ensure!(
                    body.bytes <= MAX_BODY && valid_hash(&body.sha256),
                    "invalid body metadata"
                );
            }
        }
        Ok(())
    }
}

fn now_ns() -> Result<i64> {
    Utc::now()
        .timestamp_nanos_opt()
        .context("timestamp outside nanosecond clock")
}
fn utc(n: i64) -> DateTime<Utc> {
    DateTime::from_timestamp_nanos(n)
}

fn folder(id: i64) -> Result<PathBuf> {
    ensure!(id > 0, "invalid acquisition id");
    outputs::artifact(Path::new("data/cache"), &Path::new(FOLDER).join(id.to_string()))
}

fn bounded(path: &Path, max: u64) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file() && metadata.len() <= max,
        "missing or oversized receipt"
    );
    let mut bytes = Vec::new();
    File::open(path)?.take(max + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == metadata.len(), "changed receipt length");
    Ok(bytes)
}

fn create(path: &Path, b: &[u8]) -> Result<()> {
    let mut f = File::create_new(path)?;
    f.write_all(b)?;
    Ok(f.sync_all()?)
}

fn body_name(key: &str) -> String {
    format!("{key}.bin")
}

/// Hash the actual values used by the forecaster, irrespective of JSON formatting
/// and NaN payloads. Include the observation cut, station order and latest METAR.
fn grid(input: &Inputs) -> Result<String> {
    let mut b = Vec::new();
    let fl = |b: &mut Vec<u8>, x: f32| b.extend_from_slice(&if x.is_nan() { f32::NAN } else { x }.to_le_bytes());
    ensure!(
        input.series.len() == STATIONS.len() && input.latest.len() == STATIONS.len(),
        "station count"
    );
    b.extend_from_slice(b"RWM-GRID-1");
    b.extend_from_slice(
        &input
            .issue
            .timestamp_nanos_opt()
            .context("invalid issue")?
            .to_le_bytes(),
    );
    b.extend_from_slice(&(input.problems.len() as u64).to_le_bytes());
    for ((c, r), s) in input.series.iter().zip(&input.latest).zip(STATIONS) {
        b.extend_from_slice(s.slug.as_bytes());
        b.push(0);
        b.extend_from_slice(&c.start.to_le_bytes());
        b.extend_from_slice(&(c.len() as u64).to_le_bytes());
        b.push(c.report_delay() as u8);
        for value in c
            .temp
            .as_flattened()
            .as_flattened()
            .iter()
            .chain(c.precip.as_flattened().as_flattened())
            .chain(c.phys.as_flattened().as_flattened())
        {
            fl(&mut b, *value);
        }
        for o in &c.obs {
            for v in [o.temp, o.dew, o.rain, o.thunder] {
                fl(&mut b, v);
            }
        }
        b.push(u8::from(r.is_some()));
        if let Some(r) = r {
            b.extend_from_slice(&r.minute.to_le_bytes());
            fl(&mut b, r.temp);
            fl(&mut b, r.dew);
            for flag in [r.rain, r.thunder] {
                b.push(flag.map_or(2, u8::from));
            }
            b.push(match r.sky {
                Sky::Unknown => 0,
                Sky::Clear => 1,
                Sky::Partly => 2,
                Sky::Cloudy => 3,
            });
        }
    }
    Ok(sha256(&b))
}

struct Recorder<S> {
    source: S,
    time: fn() -> Result<i64>,
    dir: PathBuf,
    events: Mutex<BTreeMap<String, Event>>,
    failed: AtomicBool,
}
impl<S: Responses> Recorder<S> {
    fn new(dir: PathBuf, source: S, time: fn() -> Result<i64>) -> Self {
        Self {
            time,
            source,
            dir,
            events: Mutex::new(BTreeMap::new()),
            failed: AtomicBool::new(false),
        }
    }
    fn capture(&self, url: &str) -> Result<Option<Vec<u8>>> {
        let request_sha256 = sha256(url.as_bytes());
        let requested_ns = (self.time)()?;
        let value = self.source.get(url).ok();
        let completed_ns = (self.time)()?;
        let response = if let Some(data) = &value {
            ensure!(data.len() as u64 <= MAX_BODY, "download too large");
            create(&self.dir.join(body_name(&request_sha256)), data)?;
            Some(Body {
                bytes: data.len() as u64,
                sha256: sha256(data),
            })
        } else {
            None
        };
        let event = Event {
            request_sha256: request_sha256.clone(),
            requested_ns,
            completed_ns,
            response,
        };
        let mut map = self
            .events
            .lock()
            .map_err(|_| anyhow::anyhow!("recording interrupted"))?;
        ensure!(map.insert(request_sha256, event).is_none(), "duplicate capture");
        Ok(value)
    }
    fn finish(self, start_ns: i64, cutoff_ns: i64, grid_sha256: String) -> Result<String> {
        ensure!(
            !self.failed.load(Ordering::SeqCst),
            "an optional source could not be archived"
        );
        let events = self
            .events
            .into_inner()
            .map_err(|_| anyhow::anyhow!("recording interrupted"))?;
        let record = Record {
            format: 1,
            start_ns,
            cutoff_ns,
            grid_sha256,
            events: events.into_values().collect(),
        };
        record.validate()?;
        let b = serde_json::to_vec_pretty(&record)?;
        create(&self.dir.join(MANIFEST), &b)?;
        Ok(sha256(&b))
    }
}
impl<S: Responses> Responses for Recorder<S> {
    fn get(&self, url: &str) -> Result<Vec<u8>> {
        self.capture(url)
            .inspect_err(|_| self.failed.store(true, Ordering::SeqCst))?
            .context("recorded source failure")
    }
}

struct Replay {
    dir: PathBuf,
    events: Mutex<BTreeMap<String, Event>>,
    failed: AtomicBool,
}
impl Replay {
    fn open(dir: PathBuf, expected: &str) -> Result<(Record, Self)> {
        let b = bounded(&dir.join(MANIFEST), 1 << 20)?;
        ensure!(sha256(&b) == expected, "receipt manifest differs from the supplied id");
        let record: Record = serde_json::from_slice(&b)?;
        record.validate_as_of(now_ns()?)?;
        let events = record
            .events
            .iter()
            .cloned()
            .map(|e| (e.request_sha256.clone(), e))
            .collect();
        Ok((
            record,
            Self {
                dir,
                events: Mutex::new(events),
                failed: AtomicBool::new(false),
            },
        ))
    }
    fn read(&self, url: &str) -> Result<Option<Vec<u8>>> {
        let key = sha256(url.as_bytes());
        let e = self
            .events
            .lock()
            .map_err(|_| anyhow::anyhow!("replay interrupted"))?
            .remove(&key)
            .context("unexpected or repeated request")?;
        let Some(body) = e.response else {
            return Ok(None);
        };
        let data = bounded(&self.dir.join(body_name(&key)), body.bytes)?;
        ensure!(
            data.len() as u64 == body.bytes && sha256(&data) == body.sha256,
            "response changed"
        );
        Ok(Some(data))
    }
    fn complete(self) -> Result<()> {
        ensure!(
            !self.failed.load(Ordering::SeqCst),
            "failed replay, including optional inputs"
        );
        ensure!(
            self.events
                .into_inner()
                .map_err(|_| anyhow::anyhow!("replay interrupted"))?
                .is_empty(),
            "unused requests in the receipt"
        );
        Ok(())
    }
}
impl Responses for Replay {
    fn get(&self, url: &str) -> Result<Vec<u8>> {
        self.read(url)
            .inspect_err(|_| self.failed.store(true, Ordering::SeqCst))?
            .context("recorded source failure")
    }
}

/// One explicit, local acquisition. No training or publication. A directory
/// without a completed manifest is invalid and is never reused.
pub fn capture() -> Result<(i64, String)> {
    let start = now_ns()?;
    let dir = folder(start)?;
    fs::create_dir_all(dir.parent().context("receipt path")?)?;
    fs::create_dir(&dir)?;
    let log = Recorder::new(dir, Http::default(), now_ns);
    let mut decoded = from_responses(&log, utc(start))?;
    let cutoff = now_ns()?;
    decoded.issue = utc(cutoff);
    let digest = log.finish(start, cutoff, grid(&decoded)?)?;
    Ok((start, digest))
}

/// Reconstruct a previously acquired input with the same parser. No fallback
/// to current archives, including on a non-critical request.
pub fn load(id: i64, manifest_hash: &str) -> Result<Inputs> {
    let (record, reader) = Replay::open(folder(id)?, manifest_hash)?;
    ensure!(record.start_ns == id, "wrong receipt identifier");
    let mut input = from_responses(&reader, utc(record.start_ns))?;
    reader.complete()?;
    input.issue = utc(record.cutoff_ns);
    ensure!(grid(&input)? == record.grid_sha256, "input decoder changed");
    Ok(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        clock::to_utc,
        data::open_meteo::{self, Group, Window},
    };
    use serde_json::json;

    // Stable acquisition across minute, day and year boundaries, regardless of
    // the clock on the build machine. The real decoder still uses the UTC epoch.
    const START: i64 = 1_735_689_600_000_000_000;
    const FINISH: i64 = START + 30_000_000_000;
    fn during() -> Result<i64> {
        Ok(START + 1_000_000_001)
    }

    struct Fake;
    impl Responses for Fake {
        fn get(&self, url: &str) -> Result<Vec<u8>> {
            if url == "absent" {
                anyhow::bail!("offline");
            }
            Ok(b"content".to_vec())
        }
    }
    fn record(path: &Path) -> Result<String> {
        let log = Recorder::new(path.to_owned(), Fake, during);
        let start = START;
        assert!(log.get("absent").is_err());
        assert_eq!(log.get("temperature")?, b"content");
        log.finish(start, FINISH, sha256(b"synthetic"))
    }
    #[test]
    fn replay_reconstructs_missing_sources_and_checks_every_request() -> Result<()> {
        let path = tempfile::tempdir()?;
        let digest = record(path.path())?;
        let open = || Replay::open(path.path().to_owned(), &digest).map(|v| v.1);
        let read = open()?;
        assert_eq!(read.get("temperature")?, b"content");
        assert!(read.get("absent").is_err());
        read.complete()?;
        let read = open()?;
        assert!(read.get("absent").is_err());
        assert!(read.complete().is_err());
        for fault in ["unknown", "temperature"] {
            let read = open()?;
            let _ = read.get("temperature")?;
            assert!(read.get("absent").is_err());
            assert!(read.get(fault).is_err());
            assert!(read.complete().is_err());
        }
        Ok(())
    }
    #[test]
    fn optional_cannot_hide_changed_body_or_manifest() -> Result<()> {
        let path = tempfile::tempdir()?;
        let digest = record(path.path())?;
        assert!(Replay::open(path.path().to_owned(), &sha256(b"different")).is_err());
        let (_, read) = Replay::open(path.path().to_owned(), &digest)?;
        fs::write(path.path().join(body_name(&sha256(b"temperature"))), b"corrupt")?;
        assert!(read.get("temperature").is_err());
        assert!(read.get("absent").is_err());
        assert!(read.complete().is_err());
        Ok(())
    }
    #[test]
    fn record_rejects_bad_clocks_even_with_a_new_digest() -> Result<()> {
        let path = tempfile::tempdir()?;
        let digest = record(path.path())?;
        let (mut record, _) = Replay::open(path.path().to_owned(), &digest)?;
        record.validate_as_of(FINISH)?;
        assert!(record.validate_as_of(FINISH - 1).is_err());
        let original = record.events[0].clone();
        record.events[0].completed_ns = record.cutoff_ns + 1;
        assert!(record.validate().is_err());
        record.events[0] = original.clone();
        record.events[0].requested_ns = record.start_ns - 1;
        assert!(record.validate().is_err());
        record.events[0] = original.clone();
        record.events[0].requested_ns = record.events[0].completed_ns + 1;
        assert!(record.validate().is_err());
        record.events[0] = original;
        record.cutoff_ns += 3_600_000_000_000;
        assert!(record.validate().is_err());
        Ok(())
    }

    #[test]
    fn failed_capture_cannot_seal_an_incomplete_session() -> Result<()> {
        let path = tempfile::tempdir()?;
        let log = Recorder::new(path.path().to_owned(), Fake, during);
        let start = START;
        log.get("temperature")?;
        assert!(log.get("temperature").is_err());
        assert!(log.finish(start, FINISH, sha256(b"synthetic")).is_err());
        assert!(!path.path().join(MANIFEST).exists());
        Ok(())
    }

    // Simulate 14 complete temperature series, failure of the other services,
    // and the actual application fallback to a separate request per airport.
    struct Weather {
        url: String,
        bytes: Vec<u8>,
    }
    impl Responses for Weather {
        fn get(&self, url: &str) -> Result<Vec<u8>> {
            ensure!(url == self.url, "simulated outage");
            Ok(self.bytes.clone())
        }
    }
    #[test]
    fn production_decoder_replays_offline_and_detects_one_changed_value() -> Result<()> {
        let path = tempfile::tempdir()?;
        let start = START;
        let hour = hour_of(utc(start));
        let key = "temperature_2m_gfs_seamless";
        let stamps: Vec<_> = (1..=72)
            .map(|t| to_utc(hour + t).format("%FT%H:%M").to_string())
            .collect();
        let rows: Vec<_> = STATIONS
            .iter()
            .enumerate()
            .map(|(i, s)| {
                json!({
                    "latitude":s.lat,"longitude":s.lon,"utc_offset_seconds":0,
                    "hourly_units":{"time":"iso8601",(key):"°C"},
                    "hourly":{"time":stamps,(key):vec![9.+i as f64;72]}
                })
            })
            .collect();
        let source = Weather {
            url: open_meteo::url(
                Group::Temp,
                &STATIONS,
                &[],
                Window::Around {
                    past_days: 2,
                    forecast_days: 5,
                },
            ),
            bytes: serde_json::to_vec(&rows)?,
        };
        let log = Recorder::new(path.path().to_owned(), source, during);
        let mut initial = from_responses(&log, utc(start))?;
        let cutoff = FINISH;
        initial.issue = utc(cutoff);
        let expected = grid(&initial)?;
        let digest = log.finish(start, cutoff, expected.clone())?;
        let (record, replay) = Replay::open(path.path().to_owned(), &digest)?;
        assert!(record.events.len() > 14);
        let mut actual = from_responses(&replay, utc(start))?;
        replay.complete()?;
        actual.issue = utc(cutoff);
        assert_eq!(grid(&actual)?, expected);
        let k = actual.series[4].index(hour + 1).unwrap();
        assert_eq!(actual.series[4].temp[k][0][1], 13.);
        actual.series[4].temp[k][0][1] += 0.01;
        assert_ne!(grid(&actual)?, expected);
        Ok(())
    }
}
