//! Collects what is needed to issue a forecast right now.

use super::forecast::Inputs;
use crate::{
    clock::{hour_of, to_utc},
    data::{
        http::Http,
        observations::{self as obs, Obs, Readings},
        open_meteo::{self, Group, View, Window},
        CitySeries, LEADS,
    },
    stations::{Source, Station, STATIONS},
};
use anyhow::{Context, Result};
use chrono::{DateTime, Datelike, Days, Utc};
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{io::Read, thread};

/// The daily models look 28 days back at errors that themselves use a 28-day bias.
pub const HISTORY_DAYS: u32 = 62;
/// Days between the run and the hour it forecasts, in the archive.
const ARCHIVED: [usize; LEADS] = [1, 2, 3];
/// Live runs must reach the end of the day after tomorrow in every time zone.
const FORECAST_DAYS: u32 = 5;

/// Both an HTTP transaction and an offline receipt can supply the same bytes.
/// A replay implementation must never fall back to a fresh network response.
pub trait Responses: Sync {
    fn get(&self, url: &str) -> Result<Vec<u8>>;
    fn get_json(&self, url: &str) -> Result<Value> {
        Ok(serde_json::from_slice(&self.get(url)?)?)
    }
    fn get_text(&self, url: &str) -> Result<String> {
        Ok(String::from_utf8(self.get(url)?)?)
    }
}

impl Responses for Http {
    fn get(&self, url: &str) -> Result<Vec<u8>> {
        Http::get(self, url)
    }
}

pub fn fetch(issue: DateTime<Utc>) -> Result<Inputs> {
    from_responses(&Http::default(), issue)
}

pub fn from_responses(http: &impl Responses, issue: DateTime<Utc>) -> Result<Inputs> {
    let now = hour_of(issue);
    let start = now - now.rem_euclid(24) - 24 * i64::from(HISTORY_DAYS);
    let len = (HISTORY_DAYS + FORECAST_DAYS) as usize * 24;
    let mut series = vec![CitySeries::new(start, len); STATIONS.len()];
    let mut problems = Vec::new();

    let forecasts = |group: Group, leads: &[usize], window: Window| -> Result<Vec<Value>> {
        open_meteo::locations(
            http.get_json(&open_meteo::url(group, &STATIONS, leads, window))?,
            STATIONS.len(),
        )
    };
    let past = Window::Around {
        past_days: HISTORY_DAYS,
        forecast_days: 1,
    };
    let ahead = Window::Around {
        past_days: 2,
        forecast_days: FORECAST_DAYS,
    };

    let (archives, live, readings, daily_files) = thread::scope(|scope| {
        // Every age of the past forecasts: the shared networks learn from each how it errs at the station.
        let archives = Group::ALL.map(|g| (g, scope.spawn(move || forecasts(g, &ARCHIVED, past))));
        let live = Group::ALL.map(|g| (g, scope.spawn(move || forecasts(g, &[], ahead))));
        let readings = scope.spawn(|| station_reports(http, issue));
        let daily_files = scope.spawn(|| STATIONS.map(|s| meteostat(http, s.source, start, len, issue)));
        (
            archives.map(|(g, t)| (g, t.join().expect("archive thread"))),
            live.map(|(g, t)| (g, t.join().expect("forecast thread"))),
            readings.join().expect("station thread"),
            daily_files.join().expect("meteostat thread"),
        )
    });

    // Preserve the original hindcast mask even when a fresh run now exists.
    let batches = archives
        .into_iter()
        .map(|(g, r)| (g, r, View::Archive, "past forecasts"));
    let batches = batches.chain(
        live.into_iter()
            .map(|(g, r)| (g, r, View::Live { issue: now }, "live forecasts")),
    );
    for (group, result, view, what) in batches {
        let stored =
            result.and_then(|payloads| open_meteo::store_batch(&mut series, &STATIONS, &payloads, group, view));
        match (stored, group, view) {
            (Ok(()), ..) => {}
            // Nothing can be forecast without live temperatures: keep the last published run instead.
            (Err(e), Group::Temp, View::Live { .. }) => return Err(e.context("live temperature forecasts")),
            (Err(e), ..) => problems.push(format!("{what} ({}): {e:#}", group.key())),
        }
    }

    let (readings, trouble) = readings;
    problems.extend(trouble);
    let mut latest = Vec::new();
    for ((city, station), file) in series.iter_mut().zip(&STATIONS).zip(daily_files) {
        let reports = match station.source {
            Source::Metar { iem, .. } => readings.get(iem).map_or(&[][..], Vec::as_slice),
            Source::Meteostat(_) => &[],
        };
        let minute = issue.timestamp().div_euclid(60);
        // Both inputs are sorted at source. Truncate reports *before* alignment:
        // an unissued 21:01 reading is closer to 21:00 than a known 20:50 one.
        let reports = known_reports(reports, minute);
        latest.push(obs::latest(reports, minute).cloned());
        city.obs = match file {
            Some(Ok(observed)) => observed,
            Some(Err(e)) => {
                problems.push(format!("{} observations: {e:#}", station.label));
                vec![Obs::MISSING; len]
            }
            None => obs::hourly(reports, start, len),
        };
        enforce_window(city, station, now);
    }
    Ok(Inputs {
        issue,
        series,
        latest,
        problems,
    })
}

fn known_reports(reports: &[obs::Reading], now: i64) -> &[obs::Reading] {
    &reports[..reports.partition_point(|r| r.minute <= now)]
}

fn enforce_window(city: &mut CitySeries, station: &Station, now: i64) {
    let last = match station.source {
        Source::Metar { .. } => now + 1,
        Source::Meteostat(_) => now - station.report_lag() as i64,
    };
    let keep = (last + 1 - city.start).clamp(0, city.len() as i64) as usize;
    city.obs[keep..].fill(Obs::MISSING);
}

/// METAR reports keyed by IEM id, from the archive or, failing that, from aviationweather.gov.
fn station_reports(http: &impl Responses, issue: DateTime<Utc>) -> (Readings, Option<String>) {
    let today = issue.date_naive();
    let url = obs::iem_url(
        &STATIONS,
        today - Days::new(u64::from(HISTORY_DAYS)),
        today + Days::new(1),
    );
    let archive = http.get_text(&url).map(|csv| obs::parse_iem(&csv)).and_then(|r| {
        anyhow::ensure!(!r.is_empty(), "no reports in the answer");
        Ok(r)
    });
    let error = match archive {
        Ok(readings) => return (readings, None),
        Err(e) => e,
    };
    let note = format!("station archive unavailable, using one week from the backup feed: {error:#}");
    (backup_reports(http), Some(note))
}

/// One week of METAR from aviationweather.gov. The service returns at most 400
/// reports per request, hence one request per station.
pub fn backup_reports(http: &impl Responses) -> Readings {
    let station = |s: &Station| {
        let Source::Metar { iem, icao } = s.source else {
            return None;
        };
        let payload = http.get_json(&obs::awc_url(std::slice::from_ref(s), 168)).ok()?;
        Some((iem.to_string(), obs::parse_awc(&payload).remove(icao)?))
    };
    STATIONS.iter().filter_map(station).collect()
}

/// Check the expanded file too. Never parse a truncated prefix as a complete year.
fn decompress_csv(file: &[u8], limit: u64) -> Result<String> {
    let mut csv = String::new();
    let mut reader = MultiGzDecoder::new(file).take(limit + 1);
    let count = reader.read_to_string(&mut csv)?;
    anyhow::ensure!(count as u64 <= limit, "expanded observation file exceeds limit");
    Ok(csv)
}

fn meteostat(
    http: &impl Responses,
    source: Source,
    start: i64,
    len: usize,
    issue: DateTime<Utc>,
) -> Option<Result<Vec<Obs>>> {
    let Source::Meteostat(id) = source else { return None };
    let load = || -> Result<Vec<Obs>> {
        let mut out = vec![Obs::MISSING; len];
        for year in to_utc(start).year()..=issue.year() {
            let file = http.get(&obs::meteostat_url(id, year)).context("Meteostat")?;
            let csv = decompress_csv(&file, 256 << 20)?;
            for (o, new) in out.iter_mut().zip(obs::parse_meteostat(&csv, start, len)) {
                if !new.temp.is_nan() || !new.rain.is_nan() {
                    *o = new;
                }
            }
        }
        Ok(out)
    };
    Some(load())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expansion_limit_is_global_and_never_silently_truncates() {
        use std::io::Write;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(b"ABC").unwrap();
        let compressed = encoder.finish().unwrap();
        let both = compressed.repeat(2);
        assert_eq!(decompress_csv(&both, 6).unwrap(), "ABCABC");
        assert!(decompress_csv(&both, 5).is_err());
        assert!(decompress_csv(&both[..both.len() - 1], 6).is_err());
        assert!(decompress_csv(b"not a gzip", 6).is_err());
    }
    #[test]
    fn alignment_cannot_select_a_closer_but_future_report() {
        let input="station,valid,tmpc,wxcodes\nX,1970-01-01 20:50,10,\nX,1970-01-01 20:59,15,RA\nX,1970-01-01 21:01,20,TSRA\n";
        let records = &obs::parse_iem(input)["X"];
        let window = known_reports(records, 20 * 60 + 55);
        let o = obs::hourly(window, 20, 2)[1];
        assert_eq!((o.temp, o.rain, o.thunder), (10., 0., 0.));
    }
    #[test]
    fn slow_file_has_a_day_of_nominal_lag() {
        let mut series = CitySeries::new(0, 72);
        for o in &mut series.obs {
            o.temp = 20.;
            o.rain = 1.;
        }
        enforce_window(&mut series, &STATIONS[8], 48);
        assert_eq!(series.obs[24].temp, 20.);
        assert!(series.obs[25..].iter().all(|o| o.temp.is_nan() && o.rain.is_nan()));
    }
}
