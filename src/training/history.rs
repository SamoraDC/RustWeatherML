//! Multi-year archive of forecasts and observations, cached on disk.
//!
//! Finished chunks are never downloaded twice, so a monthly refit costs a few
//! hundred weighted API calls; the very first one needs about 8,000 and pauses
//! by itself to stay inside the free Open-Meteo quota.

use crate::{
    clock::{date_start, parse_hour, to_utc},
    data::{
        http::Http,
        observations as obs,
        open_meteo::{self, Group, View, Window},
        CitySeries,
    },
    stations::{Source, Station, STATIONS},
};
use anyhow::{Context, Result};
use chrono::{Datelike, Days, NaiveDate};
use flate2::read::GzDecoder;
use rayon::prelude::*;
use std::{
    collections::VecDeque,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Mutex,
    thread::sleep,
    time::{Duration, Instant},
};

/// Days per request.
const CHUNK_DAYS: u64 = 112;

/// First and last day of each request.
pub type Chunk = (NaiveDate, NaiveDate);

pub fn chunks(start: NaiveDate, end: NaiveDate) -> Vec<Chunk> {
    std::iter::successors(Some(start), |d| d.checked_add_days(Days::new(CHUNK_DAYS)))
        .take_while(|d| *d <= end)
        .map(|d| (d, end.min(d + Days::new(CHUNK_DAYS - 1))))
        .collect()
}

/// Sliding-window accounting of weighted API calls.
pub struct Quota {
    per_minute: f64,
    per_hour: f64,
    spent: VecDeque<(Instant, f64)>,
}

impl Quota {
    pub fn new(per_minute: f64, per_hour: f64) -> Self {
        Self {
            per_minute,
            per_hour,
            spent: VecDeque::new(),
        }
    }

    /// How long to wait before a call of this weight fits.
    pub fn delay(&self, weight: f64, now: Instant) -> Duration {
        let wait = |limit: f64, window: Duration| {
            let recent: Vec<_> = self
                .spent
                .iter()
                .filter(|(t, _)| now.duration_since(*t) < window)
                .collect();
            let mut used: f64 = recent.iter().map(|(_, w)| w).sum();
            for (t, w) in recent {
                if used + weight <= limit {
                    break;
                }
                used -= w;
                if used + weight <= limit || used <= 0.0 {
                    return window - now.duration_since(*t);
                }
            }
            Duration::ZERO
        };
        wait(self.per_minute, Duration::from_secs(60)).max(wait(self.per_hour, Duration::from_secs(3600)))
    }

    pub fn spend(&mut self, weight: f64, now: Instant) {
        self.spent.push_back((now, weight));
    }
}

/// Downloads through a directory of immutable files.
struct Cache {
    dir: PathBuf,
    http: Http,
    quota: Mutex<Quota>,
    offline: bool,
}

impl Cache {
    /// Validate every hit and every download. Missing or malformed chunks fail closed.
    /// `weight` is what the download costs in quota.
    fn get(&self, name: &str, url: &str, weight: f64, valid: impl Fn(&[u8]) -> Result<()>) -> Result<Vec<u8>> {
        let path = self.dir.join(name);
        if path.try_exists()? {
            let body = fs::read(&path)?;
            valid(&body).with_context(|| format!("checking cached {name}"))?;
            return Ok(body);
        }
        if self.offline {
            anyhow::bail!("offline cache missing {name}. Prepare an exact time slice before fitting.");
        }
        loop {
            let mut quota = self.quota.lock().expect("quota lock");
            let pause = quota.delay(weight, Instant::now());
            if pause.is_zero() {
                quota.spend(weight, Instant::now());
                break;
            }
            drop(quota);
            sleep(pause.min(Duration::from_secs(30)));
        }
        let body = self.http.get(url).with_context(|| format!("downloading {name}"))?;
        valid(&body).with_context(|| format!("checking {name}"))?;
        fs::create_dir_all(path.parent().expect("cache file has a directory"))?;
        fs::write(&path, &body)?;
        Ok(body)
    }
}

/// Loads every city from `start` to `end`, inclusive, downloading what is missing
/// unless `offline`, in which case a missing file is a hard error.
pub fn load(dir: &Path, start: NaiveDate, end: NaiveDate, offline: bool) -> Result<Vec<CitySeries>> {
    anyhow::ensure!(
        start <= end
            && start >= super::open::START.parse::<NaiveDate>()?
            && end <= super::open::END.parse::<NaiveDate>()?,
        "request outside the open study dates"
    );
    // The station archive only has a yearly endpoint. Never ask a provider to
    // return later months and then discard them locally.
    if !offline {
        anyhow::ensure!(
            start.ordinal() == 1 && end.month() == 12 && end.day() == 31,
            "partial Meteostat years need an offline, physically bounded export"
        );
    }
    let quota = Mutex::new(Quota::new(480.0, 4700.0));
    let cache = Cache {
        dir: dir.to_path_buf(),
        http: Http::default(),
        quota,
        offline,
    };
    let first = date_start(start);
    let len = (date_start(end) + 24 - first) as usize;
    let mut cities: Vec<CitySeries> = STATIONS.iter().map(|_| CitySeries::new(first, len)).collect();

    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| {
        cities.par_iter_mut().zip(&STATIONS).try_for_each(|(series, station)| {
            chunks(start, end).into_iter().try_for_each(|chunk| {
                Group::ALL
                    .into_iter()
                    .try_for_each(|group| forecasts(&cache, series, station, group, chunk))
            })
        })
    })?;

    let mut readings = obs::Readings::new();
    for (from, to) in chunks(start, end) {
        let url = obs::iem_url(&STATIONS, from, to + Days::new(1));
        let name = format!("metar/{from}_{to}.csv");
        let csv = cache.get(&name, &url, 0.0, |b| {
            anyhow::ensure!(b.starts_with(b"station,valid"), "not a METAR table");
            Ok(())
        })?;
        for (id, mut list) in obs::parse_iem(&String::from_utf8(csv)?) {
            anyhow::ensure!(
                list.iter()
                    .all(|r| (date_start(from)..date_start(to) + 24).contains(&r.minute.div_euclid(60))),
                "METAR outside the requested interval in {name}"
            );
            readings.entry(id).or_default().append(&mut list);
        }
    }
    for (series, station) in cities.iter_mut().zip(&STATIONS) {
        series.obs = match station.source {
            Source::Metar { iem, .. } => {
                let mut list = readings.remove(iem).unwrap_or_default();
                list.sort_by_key(|r| r.minute);
                obs::hourly(&list, first, len)
            }
            Source::Meteostat(id) => meteostat(&cache, id, first, len, start.year()..=end.year(), end)?,
        };
    }
    Ok(cities)
}

fn forecasts(cache: &Cache, series: &mut CitySeries, station: &Station, group: Group, (from, to): Chunk) -> Result<()> {
    let columns = match group {
        Group::Temp | Group::Precip | Group::Icon => 21.0,
        Group::Gfs => 9.0,
    };
    let days = (to - from).num_days() as f64 + 1.0;
    let weight = f64::max(1.0, columns / 10.0) * f64::max(1.0, days / 14.0);
    let url = open_meteo::url(
        group,
        std::slice::from_ref(station),
        &[1, 2, 3],
        Window::Dates { start: from, end: to },
    );
    let parse = |body: &[u8]| -> Result<serde_json::Value> {
        let value = open_meteo::locations(serde_json::from_slice(body)?, 1)?.remove(0);
        let times = value["hourly"]["time"].as_array().context("missing hours")?;
        let first = date_start(from);
        anyhow::ensure!(
            times.len() as i64 == date_start(to) + 24 - first
                && times
                    .iter()
                    .enumerate()
                    .all(|(i, t)| t.as_str().and_then(parse_hour) == Some(first + i as i64)),
            "wrong chunk calendar for {}",
            station.slug
        );
        open_meteo::validate_location(&value, station)?;
        let mut check = CitySeries::new(first, times.len());
        open_meteo::store(&mut check, &value, group, View::Archive)?;
        Ok(value)
    };
    let name = format!("nwp/{}_{}_{from}_{to}.json", group.key(), station.slug);
    let body = cache.get(&name, &url, weight, |b| parse(b).map(drop))?;
    open_meteo::store(series, &parse(&body)?, group, View::Archive).context(name)
}

fn meteostat(
    cache: &Cache,
    id: &str,
    first: i64,
    len: usize,
    years: std::ops::RangeInclusive<i32>,
    end: NaiveDate,
) -> Result<Vec<obs::Obs>> {
    let mut out = vec![obs::Obs::MISSING; len];
    for year in years {
        let lo = to_utc(first)
            .date_naive()
            .max(NaiveDate::from_ymd_opt(year, 1, 1).context("invalid year")?);
        let hi = end.min(NaiveDate::from_ymd_opt(year, 12, 31).context("invalid year")?);
        let name = format!("meteostat/{id}_{lo}_{hi}.csv.gz");
        let file = cache.get(&name, &obs::meteostat_url(id, year), 0., |b| {
            bounded_meteostat(b, lo, hi).map(drop)
        })?;
        let csv = bounded_meteostat(&file, lo, hi)?;
        for (o, new) in out.iter_mut().zip(obs::parse_meteostat(&csv, first, len)) {
            if !new.temp.is_nan() || !new.rain.is_nan() {
                *o = new;
            }
        }
    }
    Ok(out)
}

fn bounded_meteostat(file: &[u8], lo: NaiveDate, hi: NaiveDate) -> Result<String> {
    let mut csv = String::new();
    GzDecoder::new(file).read_to_string(&mut csv)?;
    let mut lines = csv.lines();
    let header: Vec<_> = lines
        .next()
        .context("missing station header")?
        .split(',')
        .map(str::trim)
        .collect();
    let at = |key: &str| {
        header
            .iter()
            .position(|k| *k == key)
            .with_context(|| format!("missing {key} column"))
    };
    let (year, month, day, hour) = (at("year")?, at("month")?, at("day")?, at("hour")?);
    at("temp")?;
    at("temp_source")?;
    let mut prev = None;
    for row in lines.filter(|s| !s.trim().is_empty()) {
        let cells: Vec<_> = row.split(',').map(str::trim).collect();
        anyhow::ensure!(cells.len() == header.len(), "truncated station row");
        let d = NaiveDate::from_ymd_opt(cells[year].parse()?, cells[month].parse()?, cells[day].parse()?)
            .context("bad station date")?;
        let h = cells[hour].parse::<u32>()?;
        anyhow::ensure!(
            (lo..=hi).contains(&d) && h < 24 && prev.is_none_or(|x| x < (d, h)),
            "out-of-range, duplicate or unordered Meteostat row"
        );
        prev = Some((d, h));
    }
    anyhow::ensure!(prev.is_some(), "no station data");
    Ok(csv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn era_is_checked_inside_the_file_not_just_in_the_name() {
        let check = |row: &str| {
            let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            writeln!(gzip, "year,month,day,hour,temp,temp_source\n{row}").unwrap();
            bounded_meteostat(
                &gzip.finish().unwrap(),
                "2025-01-01".parse().unwrap(),
                "2025-11-30".parse().unwrap(),
            )
        };
        assert!(check("2025,11,30,23,12,ghcnh").is_ok());
        assert!(check("2025,12,01,00,12,ghcnh").is_err());
        assert!(check("2025,11,30,23,12,ghcnh\n2025,11,30,23,12,ghcnh").is_err());
    }
    #[test]
    fn malformed_cache_hit_also_fails_without_network() {
        let folder = tempfile::tempdir().unwrap();
        let cache = Cache {
            dir: folder.path().to_owned(),
            quota: Mutex::new(Quota::new(1., 1.)),
            http: Http::default(),
            offline: true,
        };
        fs::write(folder.path().join("invalid"), "x").unwrap();
        assert!(cache.get("invalid", "", 1., |_| anyhow::bail!("bad")).is_err());
    }
}
