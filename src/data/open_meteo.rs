//! Open-Meteo client: seven NWP models, live and as they were 1–3 days earlier.
//!
//! Weather data by Open-Meteo.com, licensed under CC BY 4.0.

use super::{CitySeries, LEADS};
use crate::{
    clock::{parse_hour, Hour},
    stations::Station,
};
use anyhow::{bail, Context, Result};
use chrono::NaiveDate;
use serde_json::Value;

pub struct Model {
    /// Identifier in the API.
    pub api: &'static str,
    /// Short key used in feature names.
    pub key: &'static str,
    /// Name shown to people.
    pub label: &'static str,
}

const fn model(api: &'static str, key: &'static str, label: &'static str) -> Model {
    Model { api, key, label }
}

pub const MODELS: [Model; 7] = [
    model("ecmwf_ifs025", "ecmwf", "ECMWF IFS"),
    model("gfs_seamless", "gfs", "NOAA GFS"),
    model("icon_seamless", "icon", "DWD ICON"),
    model("gem_seamless", "gem", "ECCC GEM"),
    model("jma_seamless", "jma", "JMA GSM"),
    model("meteofrance_seamless", "mf", "Météo-France ARPEGE"),
    model("ecmwf_aifs025_single", "aifs", "ECMWF AIFS (AI)"),
];

/// Physical drivers and the group that supplies them. Order defines `CitySeries::phys`.
pub const PHYS: [(Group, &str); 10] = [
    (Group::Icon, "dew_point_2m"),
    (Group::Icon, "cloud_cover"),
    (Group::Icon, "wind_speed_10m"),
    (Group::Icon, "wind_direction_10m"),
    (Group::Icon, "wind_gusts_10m"),
    (Group::Icon, "pressure_msl"),
    (Group::Icon, "shortwave_radiation"),
    (Group::Gfs, "cape"),
    (Group::Gfs, "cloud_cover"),
    (Group::Gfs, "dew_point_2m"),
];

/// One API request covers one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// Temperature from every model.
    Temp,
    /// Precipitation from every model.
    Precip,
    /// Wind, humidity, clouds, pressure and radiation from DWD ICON.
    Icon,
    /// Convective energy and clouds from NOAA GFS.
    Gfs,
}

impl Group {
    pub const ALL: [Group; 4] = [Group::Temp, Group::Precip, Group::Icon, Group::Gfs];

    pub fn key(self) -> &'static str {
        match self {
            Group::Temp => "temp",
            Group::Precip => "precip",
            Group::Icon => "icon",
            Group::Gfs => "gfs",
        }
    }

    fn models(self) -> String {
        match self {
            Group::Temp | Group::Precip => MODELS.map(|m| m.api).join(","),
            Group::Icon => "icon_seamless".into(),
            Group::Gfs => "gfs_seamless".into(),
        }
    }

    fn variables(self) -> Vec<&'static str> {
        match self {
            Group::Temp => vec!["temperature_2m"],
            Group::Precip => vec!["precipitation"],
            _ => PHYS.iter().filter(|(g, _)| *g == self).map(|(_, v)| *v).collect(),
        }
    }
}

/// How a payload relates to the moment the forecast is issued.
#[derive(Debug, Clone, Copy)]
pub enum View {
    /// `*_previous_dayN` columns: what the models said N days before each hour.
    Archive,
    /// Current runs may write future hours only. A retrospective replacement of a
    /// missing archive value changes the history used to learn from errors.
    Live { issue: Hour },
}

#[derive(Debug, Clone, Copy)]
pub enum Window {
    Around { past_days: u32, forecast_days: u32 },
    Dates { start: NaiveDate, end: NaiveDate },
}

fn column(variable: &str, lead: Option<usize>, model: Option<&str>) -> String {
    let lead = lead.map_or(String::new(), |l| format!("_previous_day{}", l + 1));
    let model = model.map_or(String::new(), |m| format!("_{m}"));
    format!("{variable}{lead}{model}")
}

/// Builds the request for one group and any number of stations.
/// `leads` lists archived forecast ages in days; an empty list asks for the live runs.
pub fn url(group: Group, stations: &[Station], leads: &[usize], window: Window) -> String {
    let list = |f: fn(&Station) -> f64| stations.iter().map(|s| f(s).to_string()).collect::<Vec<_>>().join(",");
    let host = if leads.is_empty() { "api" } else { "previous-runs-api" };
    let mut hourly = Vec::new();
    for variable in group.variables() {
        if leads.is_empty() {
            hourly.push(variable.to_string());
        }
        hourly.extend(leads.iter().map(|&l| column(variable, Some(l - 1), None)));
    }
    let window = match window {
        Window::Around {
            past_days,
            forecast_days,
        } => format!("past_days={past_days}&forecast_days={forecast_days}"),
        Window::Dates { start, end } => format!("start_date={start}&end_date={end}"),
    };
    format!(
        "https://{host}.open-meteo.com/v1/forecast?latitude={}&longitude={}&elevation={}&hourly={}&models={}&timezone=GMT&temperature_unit=celsius&wind_speed_unit=kmh&precipitation_unit=mm&{window}",
        list(|s| s.lat),
        list(|s| s.lon),
        list(|s| s.elevation_m),
        hourly.join(","),
        group.models(),
    )
}

/// Splits a response into one payload per requested location.
pub fn locations(payload: Value, expected: usize) -> Result<Vec<Value>> {
    if payload["error"] == Value::Bool(true) {
        bail!("Open-Meteo: {}", payload["reason"].as_str().unwrap_or("unknown error"));
    }
    let list = match payload {
        Value::Array(list) => list,
        single => vec![single],
    };
    if list.len() != expected {
        bail!("Open-Meteo returned {} locations instead of {expected}", list.len());
    }
    Ok(list)
}

#[derive(Clone, Copy)]
enum Target {
    Temp(usize),
    Precip(usize),
    Phys(usize),
}

/// The columns of a group: destination, API variable and model suffix.
fn columns(group: Group) -> Vec<(Target, &'static str, Option<&'static str>)> {
    let per_model = |target: fn(usize) -> Target, variable| {
        MODELS
            .iter()
            .enumerate()
            .map(|(m, model)| (target(m), variable, Some(model.api)))
            .collect()
    };
    match group {
        Group::Temp => per_model(Target::Temp, "temperature_2m"),
        Group::Precip => per_model(Target::Precip, "precipitation"),
        _ => PHYS
            .iter()
            .enumerate()
            .filter(|(_, (g, _))| *g == group)
            .map(|(k, (_, variable))| (Target::Phys(k), *variable, None))
            .collect(),
    }
}

/// Network and cache entry points require complete metadata. The parser `store`
/// also serves explicitly constructed test fixtures with no metadata at all.
pub fn validate_location(payload: &Value, station: &Station) -> Result<()> {
    anyhow::ensure!(payload["utc_offset_seconds"].as_i64() == Some(0), "expected UTC");
    anyhow::ensure!(
        payload["hourly_units"]["time"].as_str() == Some("iso8601"),
        "expected ISO hours"
    );
    let lat = payload["latitude"].as_f64().context("missing latitude")?;
    let lon = payload["longitude"].as_f64().context("missing longitude")?;
    // Open-Meteo returns grid coordinates. The nearest two of our 14 stations
    // are >70 km apart. Allow a grid offset, but never a city permutation.
    let dy = (lat - station.lat).to_radians();
    let dx = (lon - station.lon).to_radians();
    let a =
        (0.5 * dy).sin().powi(2) + lat.to_radians().cos() * station.lat.to_radians().cos() * (0.5 * dx).sin().powi(2);
    anyhow::ensure!(
        (-90.0..=90.0).contains(&lat)
            && (-180.0..=180.0).contains(&lon)
            && (0.0..=(35.0_f64 / 12742.0).sin().powi(2)).contains(&a),
        "grid coordinate mismatch for {}",
        station.slug
    );
    Ok(())
}

/// Validate the entire multi-location document before changing *any* city.
pub fn store_batch(
    series: &mut [CitySeries],
    stations: &[Station],
    payloads: &[Value],
    group: Group,
    view: View,
) -> Result<()> {
    anyhow::ensure!(
        !series.is_empty() && series.len() == stations.len() && stations.len() == payloads.len(),
        "batch size mismatch"
    );
    let mut staged = series.to_vec();
    for ((city, station), payload) in staged.iter_mut().zip(stations).zip(payloads) {
        validate_location(payload, station)?;
        if let (Group::Temp, View::Live { issue }) = (group, view) {
            let stamps = payload["hourly"]["time"].as_array().context("missing hours")?;
            let t = |x: &Value| x.as_str().and_then(parse_hour);
            anyhow::ensure!(
                stamps.first().and_then(t).is_some_and(|h| h <= issue + 1)
                    && stamps
                        .last()
                        .and_then(t)
                        .is_some_and(|h| h >= issue + 24 * LEADS as i64)
                    && city.index(issue + 1).is_some()
                    && city.index(issue + 24 * LEADS as i64).is_some(),
                "truncated live temperature horizon for {}",
                station.slug
            );
        }
        store(city, payload, group, view).with_context(|| station.slug)?;
    }
    for (dst, src) in series.iter_mut().zip(staged) {
        *dst = src;
    }
    Ok(())
}

fn scale(variable: &str, name: &str, payload: &Value) -> Result<f32> {
    let Some(units) = payload.get("hourly_units") else {
        return Ok(1.);
    };
    let unit = units[name]
        .as_str()
        .with_context(|| format!("missing units for {name}"))?;
    let required = match variable {
        "temperature_2m" | "dew_point_2m" => "°C",
        "precipitation" => "mm",
        "cloud_cover" => "%",
        "wind_speed_10m" | "wind_gusts_10m" => {
            if unit == "m/s" {
                return Ok(3.6);
            }
            "km/h"
        }
        "wind_direction_10m" => "°",
        "pressure_msl" => "hPa",
        "shortwave_radiation" => "W/m²",
        "cape" => "J/kg",
        _ => bail!("unknown physical quantity {name}"),
    };
    anyhow::ensure!(unit == required, "bad unit {unit} for {name}, expected {required}");
    Ok(1.)
}

/// Copies one location's columns into the city's grid. Columns or values that
/// are absent or null are simply left as NaN.
pub fn store(series: &mut CitySeries, payload: &Value, group: Group, view: View) -> Result<()> {
    if let Some(offset) = payload.get("utc_offset_seconds") {
        anyhow::ensure!(offset.as_i64() == Some(0), "expected zero UTC offset");
    }
    if let Some(units) = payload.get("hourly_units") {
        anyhow::ensure!(units["time"].as_str() == Some("iso8601"), "bad hour unit");
    }
    let hourly = payload["hourly"]
        .as_object()
        .context("response has no `hourly` block")?;
    let times = hourly
        .get("time")
        .and_then(Value::as_array)
        .context("hourly.time is not a list")?;
    anyhow::ensure!(!times.is_empty(), "empty forecast response");
    let mut previous = None;
    let mut slots = Vec::with_capacity(times.len());
    for t in times {
        let stamp = t
            .as_str()
            .filter(|s| s.ends_with(":00"))
            .context("expected an exact UTC hour")?;
        let h = parse_hour(stamp).context("invalid forecast time")?;
        anyhow::ensure!(previous.is_none_or(|p| p + 1 == h), "non-contiguous forecast hours");
        slots.push(series.index(h));
        previous = Some(h);
    }
    // Reject malformed sources atomically, including a partial last column.
    for (key, v) in hourly {
        if key == "time" {
            continue;
        }
        let values = v.as_array().with_context(|| format!("{key} is not an hourly array"))?;
        anyhow::ensure!(values.len() == slots.len(), "wrong number of hours in {key}");
        anyhow::ensure!(
            values
                .iter()
                .all(|x| x.is_null() || x.as_f64().is_some_and(|z| (z as f32).is_finite())),
            "non-numeric forecast in {key}"
        );
    }

    let mut prepared = Vec::new();
    for (target, variable, model) in columns(group) {
        for lead in 0..LEADS {
            let name = column(variable, matches!(view, View::Archive).then_some(lead), model);
            let Some(values) = hourly.get(&name).and_then(Value::as_array) else {
                continue;
            };
            let multiplier = scale(variable, &name, payload)?;
            anyhow::ensure!(
                values
                    .iter()
                    .filter_map(Value::as_f64)
                    .all(|z| (z as f32 * multiplier).is_finite()),
                "unit conversion overflow in {name}"
            );
            prepared.push((target, lead, multiplier, values));
        }
    }
    anyhow::ensure!(!prepared.is_empty(), "no recognized {} columns", group.key());
    if let (Group::Temp, View::Live { issue }) = (group, view) {
        let end = issue + 24 * LEADS as i64;
        for (pos, slot) in slots.iter().enumerate() {
            if let Some(i) = slot {
                let hour = series.hour(*i);
                if issue < hour && hour <= end {
                    anyhow::ensure!(
                        prepared.iter().any(|(_, _, _, v)| v[pos].as_f64().is_some()),
                        "no live temperature at {hour}"
                    );
                }
            }
        }
    }
    for (target, lead, multiplier, values) in prepared {
        for (slot, value) in slots.iter().zip(values) {
            let (Some(i), Some(value)) = (*slot, value.as_f64()) else {
                continue;
            };
            if matches!(view,View::Live{issue} if series.hour(i) <= issue) {
                continue;
            }
            let cell = match target {
                Target::Temp(m) => &mut series.temp[i][lead][m],
                Target::Precip(m) => &mut series.precip[i][lead][m],
                Target::Phys(k) => &mut series.phys[i][lead][k],
            };
            *cell = value as f32 * multiplier;
        }
    }
    Ok(())
}
