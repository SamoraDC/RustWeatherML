//! Station readings: METAR reports (IEM archive, aviationweather.gov as backup)
//! and Meteostat hourly files.

use super::quality::HourlyReading;
use crate::{
    clock::Hour,
    stations::{Source, Station},
};
use chrono::{NaiveDate, NaiveDateTime};
use serde_json::Value;
use std::collections::HashMap;

/// What the station measured for one hour. Missing values are NaN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obs {
    pub temp: f32,
    pub dew: f32,
    /// 1.0 if any precipitation was reported during the hour ending now, else 0.0.
    pub rain: f32,
    pub thunder: f32,
}

impl Obs {
    pub const MISSING: Obs = Obs {
        temp: f32::NAN,
        dew: f32::NAN,
        rain: f32::NAN,
        thunder: f32::NAN,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Sky {
    Unknown,
    Clear,
    Partly,
    Cloudy,
}

/// A single station report.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// Minutes since the Unix epoch, UTC.
    pub minute: i64,
    pub temp: f32,
    pub dew: f32,
    pub rain: Option<bool>,
    pub thunder: Option<bool>,
    pub sky: Sky,
}

/// Readings grouped by station id, in chronological order.
pub type Readings = HashMap<String, Vec<Reading>>;

const DESCRIPTORS: [&str; 8] = ["SH", "TS", "FZ", "BL", "MI", "BC", "PR", "DR"];
const PRECIPITATION: [&str; 9] = ["DZ", "RA", "SN", "SG", "PL", "GR", "GS", "UP", "IC"];

/// True when a METAR weather group reports precipitation at the station itself
/// (`VC..` is "in the vicinity" and `RE..` is "recent", neither counts).
pub fn is_precipitation(codes: &str) -> bool {
    codes.split_whitespace().any(|token| {
        let mut rest = token.trim_start_matches(['+', '-']);
        while let Some(stripped) = DESCRIPTORS.iter().find_map(|d| rest.strip_prefix(d)) {
            rest = stripped;
        }
        PRECIPITATION.iter().any(|p| rest.starts_with(p))
    })
}

pub fn is_thunder(codes: &str) -> bool {
    codes
        .split_whitespace()
        .any(|token| token.trim_start_matches(['+', '-']).starts_with("TS"))
}

fn sky<'a>(layers: impl Iterator<Item = &'a str>) -> Sky {
    layers
        .map(|layer| match layer.trim() {
            "CLR" | "SKC" | "NSC" | "NCD" | "CAVOK" => Sky::Clear,
            "FEW" | "SCT" => Sky::Partly,
            "BKN" | "OVC" | "VV" | "OVX" => Sky::Cloudy,
            _ => Sky::Unknown,
        })
        .max()
        .unwrap_or(Sky::Unknown)
}

/// Minutes since the epoch for the `YYYY-MM-DD HH:MM` stamps used by IEM.
pub fn parse_minute(stamp: &str) -> Option<i64> {
    let t = NaiveDateTime::parse_from_str(stamp.trim(), "%Y-%m-%d %H:%M").ok()?;
    Some(t.and_utc().timestamp().div_euclid(60))
}

fn header_index(header: &str) -> HashMap<&str, usize> {
    header
        .split(',')
        .enumerate()
        .map(|(i, name)| (name.trim(), i))
        .collect()
}

fn sort_by_time(mut readings: Readings) -> Readings {
    readings.values_mut().for_each(|r| r.sort_by_key(|x| x.minute));
    readings
}

pub fn iem_url(stations: &[Station], start: NaiveDate, end: NaiveDate) -> String {
    let ids: String = stations
        .iter()
        .filter_map(|s| match s.source {
            Source::Metar { iem, .. } => Some(format!("&station={iem}")),
            Source::Meteostat(_) => None,
        })
        .collect();
    let columns: String = ["tmpc", "dwpc", "p01m", "skyc1", "skyc2", "skyc3", "wxcodes"]
        .map(|c| format!("&data={c}"))
        .concat();
    format!(
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?tz=Etc/UTC&format=onlycomma&missing=empty\
         &trace=0.0001&report_type=3&report_type=4{ids}{columns}&{}&{}",
        start.format("year1=%Y&month1=%-m&day1=%-d"),
        end.format("year2=%Y&month2=%-m&day2=%-d"),
    )
}

fn temperature(x: f32) -> f32 {
    if (-100.0..=80.0).contains(&x) {
        x
    } else {
        f32::NAN
    }
}
/// Temperature and dew point in tenths of a degree from the METAR remarks.
fn detailed_temperature(metar: &str) -> Option<(f32, f32)> {
    let part = metar.split_ascii_whitespace().find_map(|s| {
        let t = s.strip_prefix('T')?;
        (t.len() == 8
            && t.bytes().all(|b| b.is_ascii_digit())
            && matches!(t.as_bytes()[0], b'0' | b'1')
            && matches!(t.as_bytes()[4], b'0' | b'1'))
        .then_some(t)
    })?;
    let read = |s: &str| -> Option<f32> {
        let number = s[1..].parse::<u16>().ok()? as f32;
        Some(if s.starts_with('1') {
            -number / 10.
        } else {
            number / 10.
        })
    };
    Some((read(&part[..4])?, read(&part[4..])?))
}

/// Either the compact Celsius archive or the extended Fahrenheit CSV.
pub fn parse_iem(csv: &str) -> Readings {
    let mut lines = csv.lines();
    let index = header_index(lines.next().unwrap_or_default());
    let mut out = Readings::new();
    for line in lines {
        let cells: Vec<&str> = line.split(',').collect();
        let get = |name: &str| index.get(name).and_then(|&i| cells.get(i)).map_or("", |c| c.trim());
        let Some(minute) = parse_minute(get("valid")) else {
            continue;
        };
        let number = |name| {
            get(name)
                .parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .unwrap_or(f32::NAN)
        };
        let celsius = |ctag, ftag| {
            if index.contains_key(ctag) {
                return number(ctag);
            }
            let f = get(ftag).parse::<f64>().unwrap_or(f64::NAN);
            if f.is_finite() {
                (((f - 32.) / 1.8 * 10.).round_ties_even() / 10.) as f32
            } else {
                f32::NAN
            }
        };
        let (temp, dew) =
            detailed_temperature(get("metar")).unwrap_or_else(|| (celsius("tmpc", "tmpf"), celsius("dwpc", "dwpf")));
        if get("station").is_empty() {
            continue;
        }
        let codes = get("wxcodes");
        let rain_amount = [number("p01m"), number("p01i")];
        let reports_weather = index.contains_key("wxcodes") && !matches!(codes, "M" | "NA" | "null" | "///");
        let rain = (reports_weather || rain_amount.iter().any(|&x| x >= 0.0))
            .then(|| is_precipitation(codes) || rain_amount.iter().any(|&x| x > 0.0));
        out.entry(get("station").to_string()).or_default().push(Reading {
            minute,
            temp: temperature(temp),
            dew: temperature(dew),
            rain,
            thunder: reports_weather.then(|| is_thunder(codes)),
            sky: sky(["skyc1", "skyc2", "skyc3"].into_iter().map(get)),
        });
    }
    sort_by_time(out)
}

pub fn awc_url(stations: &[Station], hours: u32) -> String {
    let ids: Vec<&str> = stations
        .iter()
        .filter_map(|s| match s.source {
            Source::Metar { icao, .. } => Some(icao),
            Source::Meteostat(_) => None,
        })
        .collect();
    format!(
        "https://aviationweather.gov/api/data/metar?format=json&hours={hours}&ids={}",
        ids.join(",")
    )
}

/// Parses METAR JSON from aviationweather.gov, keyed by ICAO id.
pub fn parse_awc(payload: &Value) -> Readings {
    let mut out = Readings::new();
    for report in payload.as_array().into_iter().flatten() {
        let (Some(id), Some(seconds)) = (report["icaoId"].as_str(), report["obsTime"].as_i64()) else {
            continue;
        };
        if id.is_empty() || chrono::DateTime::from_timestamp(seconds, 0).is_none() {
            continue;
        }
        let number = |name: &str| report[name].as_f64().map_or(f32::NAN, |v| temperature(v as f32));
        let codes = report["wxString"].as_str().unwrap_or("");
        let layers = report["clouds"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|l| l["cover"].as_str());
        out.entry(id.to_string()).or_default().push(Reading {
            minute: seconds.div_euclid(60) + i64::from(seconds.rem_euclid(60) != 0),
            temp: number("temp"),
            dew: number("dewp"),
            rain: Some(is_precipitation(codes)),
            thunder: Some(is_thunder(codes)),
            sky: sky(layers.chain(report["cover"].as_str())),
        });
    }
    sort_by_time(out)
}

/// Aligns readings to full hours. Temperature is the reading closest to the hour
/// (within 20 minutes); rain and thunder cover the 60 minutes that end at the hour.
pub fn hourly(readings: &[Reading], start: Hour, len: usize) -> Vec<Obs> {
    let mut out = vec![Obs::MISSING; len];
    let mut distance = vec![(i64::MAX, i64::MAX); len];
    let mut temp = vec![HourlyReading::Missing; len];
    let mut dew = vec![HourlyReading::Missing; len];
    let slot = |hour: i64| {
        hour.checked_sub(start)
            .and_then(|k| usize::try_from(k).ok())
            .filter(|&i| i < len)
    };
    let flag = |cell: &mut f32, value: Option<bool>| {
        if let Some(v) = value {
            *cell = cell.max(f32::from(u8::from(v))); // f32::max ignores NaN
        }
    };
    for r in readings {
        let hour = r.minute.div_euclid(60);
        let minute = r.minute.rem_euclid(60);
        if let Some(i) = slot(hour + i64::from(minute != 0)) {
            flag(&mut out[i].rain, r.rain);
            flag(&mut out[i].thunder, r.thunder);
        }
        let nearest = hour + i64::from(minute >= 30);
        let gap = minute.min(60 - minute);
        let rank = (gap, r.minute);
        if let Some(i) = slot(nearest).filter(|&i| temperature(r.temp).is_finite() && gap <= 20 && rank <= distance[i])
        {
            if rank != distance[i] {
                distance[i] = rank;
                temp[i] = HourlyReading::Missing;
                dew[i] = HourlyReading::Missing;
            }
            temp[i].add(r.temp);
            dew[i].add(temperature(r.dew));
        }
    }
    for (i, o) in out.iter_mut().enumerate() {
        if let Some(t) = temp[i].value() {
            o.temp = t;
            o.dew = dew[i].value().unwrap_or(f32::NAN);
        }
    }
    drop_spikes(&mut out);
    out
}

/// Causal quality heuristic. Large real jumps can also be flagged.
fn drop_spikes(obs: &mut [Obs]) {
    let mut last: Option<(usize, f32)> = None;
    for (i, o) in obs.iter_mut().enumerate() {
        if o.temp.is_nan() {
            continue;
        }
        match last {
            Some((j, t)) if i - j == 1 && (o.temp - t).abs() > 15.0 => (o.temp, o.dew) = (f32::NAN, f32::NAN),
            _ => last = Some((i, o.temp)),
        }
    }
}

/// The newest usable report at or before `now` (minutes since the epoch).
pub fn latest(readings: &[Reading], now: i64) -> Option<&Reading> {
    let r = readings
        .iter()
        .filter(|r| r.minute <= now && temperature(r.temp).is_finite())
        .max_by_key(|r| r.minute)?;
    (!readings
        .iter()
        .any(|x| x.minute == r.minute && temperature(x.temp).is_finite() && x.temp != r.temp))
    .then_some(r)
}

pub fn meteostat_url(id: &str, year: i32) -> String {
    format!("https://data.meteostat.net/hourly/{year}/{id}.csv.gz")
}

/// Parses a decompressed Meteostat hourly file. Values that Meteostat itself
/// filled with a forecast model (`dwd_mosmix`) are not observations.
pub fn parse_meteostat(csv: &str, start: Hour, len: usize) -> Vec<Obs> {
    let mut values = vec![[HourlyReading::Missing; 2]; len];
    let mut lines = csv.lines();
    let index = header_index(lines.next().unwrap_or_default());
    for line in lines {
        let cells: Vec<&str> = line.split(',').collect();
        let get = |name: &str| index.get(name).and_then(|&i| cells.get(i)).map_or("", |c| c.trim());
        let int = |name| get(name).parse::<u32>().ok();
        let hour = || {
            let date = NaiveDate::from_ymd_opt(int("year")? as i32, int("month")?, int("day")?)?;
            Some(crate::clock::hour_of(date.and_hms_opt(int("hour")?, 0, 0)?.and_utc()))
        };
        let Some(i) = hour()
            .and_then(|h| h.checked_sub(start))
            .and_then(|k| usize::try_from(k).ok())
            .filter(|&i| i < len)
        else {
            continue;
        };
        let measured = |name: &str, source: &str| match get(source) {
            s if !super::quality::thermometer(s) => f32::NAN,
            _ => get(name)
                .parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .unwrap_or(f32::NAN),
        };
        // GHCNh mixes hourly rain with totals of many hours, without saying which is which.
        let rain: f32 = match get("prcp_source") {
            "ghcnh" => f32::NAN,
            _ => measured("prcp", "prcp_source"),
        };
        values[i][0].add(temperature(measured("temp", "temp_source")));
        if rain >= 0. {
            values[i][1].add(rain);
        }
    }
    let mut out = vec![Obs::MISSING; len];
    for (o, [temperature, rain]) in out.iter_mut().zip(values) {
        o.temp = temperature.value().unwrap_or(f32::NAN);
        if let Some(v) = rain.value() {
            o.rain = f32::from(u8::from(v > 0.))
        }
    }
    drop_spikes(&mut out);
    out
}
