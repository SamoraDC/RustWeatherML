//! The 72-hour outlook as a self-contained SVG: one small panel per city.
//!
//! All panels of an image share the same degrees-per-pixel scale, so a flat
//! line really is a calm week and a cliff really is a cold front.

use super::{
    degrees,
    forecast::{CityForecast, SLOT},
};
use crate::clock::{hour_of, to_local, Hour};
use chrono::{DateTime, Timelike, Utc};
use chrono_tz::Tz;
use std::fmt::Write;

const PANEL: (f64, f64) = (446.0, 198.0);
const GAP: f64 = 8.0;
const LEGEND: f64 = 30.0;
const LEFT: f64 = 30.0;
const PLOT_WIDTH: f64 = PANEL.0 - LEFT - 10.0;
/// Vertical extent of the temperature plot and of the rain strip below it.
const TEMP: (f64, f64) = (40.0, 138.0);
const RAIN: (f64, f64) = (150.0, 178.0);
const PAST: i64 = 24;
const HOURS: i64 = PAST + super::forecast::HORIZON as i64;

const STYLE: &str = "text{font:12px system-ui,-apple-system,'Segoe UI',sans-serif;fill:#191919}.t{font-size:14px;font-weight:600}\
.m{fill:#666}.e{text-anchor:end}.c{text-anchor:middle}.v{font-weight:600}.s{fill:#fff}.ring{stroke:#fff}.g{stroke:#e7e7e7}.a{stroke:#c2c2c2}\
.o{stroke:#666}.f{stroke:#f47230}.fd{fill:#f47230}.b{fill:#f47230;fill-opacity:.18}.r{fill:#257de0}\
.o,.f{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}\
@media(prefers-color-scheme:dark){text{fill:#efefef}.m{fill:#9c9c9c}.s{fill:#191919}.ring{stroke:#191919}.g{stroke:#303030}.a{stroke:#474747}\
.o{stroke:#9c9c9c}.f{stroke:#e76624}.fd{fill:#e76624}.b{fill:#e76624;fill-opacity:.24}.r{fill:#338ced}}";

pub fn outlook(cities: &[CityForecast]) -> String {
    let columns = cities.len().clamp(1, 2);
    let rows = cities.len().div_ceil(columns);
    let width = columns as f64 * PANEL.0 + (columns + 1) as f64 * GAP;
    let height = LEGEND + rows as f64 * (PANEL.1 + GAP);
    let span = cities
        .iter()
        .filter_map(limits)
        .map(|(lo, hi)| hi - lo)
        .fold(10.0, f64::max)
        * 1.12;

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" role=\"img\" \
         aria-label=\"Temperature and chance of rain for the next 72 hours\"><style>{STYLE}</style>\
         <rect class=\"s\" width=\"{width}\" height=\"{height}\" rx=\"8\"/>{}",
        legend()
    );
    for (n, city) in cities.iter().enumerate() {
        let x = GAP + (n % columns) as f64 * (PANEL.0 + GAP);
        let y = LEGEND + (n / columns) as f64 * (PANEL.1 + GAP);
        let _ = write!(svg, "<g transform=\"translate({x} {y})\">{}</g>", panel(city, span));
    }
    svg.push_str("</svg>\n");
    svg
}

fn legend() -> String {
    "<g transform=\"translate(18 19)\"><path class=\"o\" d=\"M0-4h18\"/><text class=\"m\" x=\"24\">measured</text>\
     <path class=\"f\" d=\"M96-4h18\"/><text class=\"m\" x=\"120\">forecast</text>\
     <path class=\"b\" d=\"M184-10h18v11h-18z\"/><text class=\"m\" x=\"208\">80% range</text>\
     <path class=\"r\" d=\"M286-10h8v11h-8z\"/><text class=\"m\" x=\"300\">chance of rain (3 h)</text></g>"
        .into()
}

/// Lowest and highest temperature drawn for a city.
fn limits(city: &CityForecast) -> Option<(f64, f64)> {
    let h = &city.hourly;
    let days = city.daily.iter().skip(1).flat_map(|d| [d.max_c, d.min_c]);
    let all = city
        .measured_c
        .iter()
        .chain(&h.temperature_c)
        .chain(&h.low_c)
        .chain(&h.high_c)
        .copied()
        .chain(days)
        .flatten();
    all.fold(None, |acc, v| {
        Some(acc.map_or((v, v), |(lo, hi): (f64, f64)| (lo.min(v), hi.max(v))))
    })
}

/// `d` attribute of a line through the points; missing points interrupt it.
fn line(points: impl Iterator<Item = Option<(f64, f64)>>) -> String {
    let mut d = String::new();
    let mut previous: Option<(f64, f64)> = None;
    for point in points {
        let rounded = point.map(|(x, y)| ((x * 10.0).round() / 10.0, (y * 10.0).round() / 10.0));
        if let Some((x, y)) = rounded {
            let _ = match previous {
                None => write!(d, "M{x} {y}"),
                Some((px, py)) => write!(d, "l{} {}", trim(x - px), trim(y - py)),
            };
        }
        previous = rounded;
    }
    d
}

fn trim(value: f64) -> f64 {
    (value * 10.0).round() / 10.0 + 0.0 // `+ 0.0` turns -0 into 0
}

fn panel(city: &CityForecast, span: f64) -> String {
    let mut out = format!("<text class=\"t\" x=\"{LEFT}\" y=\"20\">{}</text>", city.label);
    let (Some((low, high)), Ok(first), Ok(tz)) = (
        limits(city),
        city.hourly.first_hour_utc.parse::<DateTime<Utc>>(),
        city.timezone.parse::<Tz>(),
    ) else {
        out.push_str("<text class=\"m\" x=\"30\" y=\"90\">no data in this run</text>");
        return out;
    };
    let now: Hour = hour_of(first) - 1;
    let start = now - PAST + 1;
    let x = |hour: Hour| LEFT + (hour - start) as f64 * PLOT_WIDTH / (HOURS - 1) as f64;
    let bottom = (low + high - span) / 2.0;
    let y = |t: f64| TEMP.1 - (t - bottom) / span * (TEMP.1 - TEMP.0);

    // Recessive frame: °C gridlines, local midnights and day names.
    let step = if span > 24.0 { 10 } else { 5 };
    let mut tick = (bottom / f64::from(step)).ceil() as i32 * step;
    while f64::from(tick) <= bottom + span {
        let at = trim(y(f64::from(tick)));
        let _ = write!(
            out,
            "<path class=\"g\" d=\"M{LEFT} {at}h{PLOT_WIDTH}\"/><text class=\"m e\" x=\"{}\" y=\"{}\">{}</text>",
            LEFT - 5.0,
            at + 4.0,
            degrees(f64::from(tick))
        );
        tick += step;
    }
    let mut day_start = start;
    for hour in start + 1..=start + HOURS {
        let local = to_local(hour, tz);
        if local.hour() != 0 && hour < start + HOURS {
            continue;
        }
        let end = hour.min(start + HOURS - 1);
        if local.hour() == 0 && hour < start + HOURS {
            let _ = write!(
                out,
                "<path class=\"g\" d=\"M{} {}V{}\"/>",
                trim(x(hour)),
                TEMP.0,
                RAIN.1
            );
        }
        if end - day_start >= 11 {
            let name = to_local(day_start, tz).format("%a %-d");
            let _ = write!(
                out,
                "<text class=\"m c\" x=\"{}\" y=\"194\">{name}</text>",
                trim((x(day_start) + x(end)) / 2.0)
            );
        }
        day_start = hour;
    }

    // Rain: one bar per three-hour slot.
    let _ = write!(out, "<path class=\"a\" d=\"M{LEFT} {}h{PLOT_WIDTH}\"/>", RAIN.1);
    let bars: Vec<(f64, f64)> = city
        .hourly
        .rain_3h
        .iter()
        .enumerate()
        .filter_map(|(n, chance)| Some((x(now + 1 + (n * SLOT) as Hour), (*chance)?)))
        .collect();
    let width = trim(SLOT as f64 * PLOT_WIDTH / (HOURS - 1) as f64 - 2.0);
    let mut shape = String::new();
    for (left, chance) in bars.iter().filter(|(_, chance)| *chance >= 0.05) {
        let height = trim(chance * (RAIN.1 - RAIN.0));
        let round = height.min(2.0);
        let _ = write!(
            shape,
            "M{} {}v-{}q0-{round} {round}-{round}h{}q{round} 0 {round} {round}v{}z",
            trim(left - 1.0),
            RAIN.1,
            trim(height - round),
            trim(width - 2.0 * round),
            trim(height - round)
        );
    }
    let _ = write!(out, "<path class=\"r\" d=\"{shape}\"/>");
    if let Some((left, chance)) = bars
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|b| b.1 >= 0.15)
    {
        let above = trim(RAIN.1 - chance * (RAIN.1 - RAIN.0) - 3.0);
        let _ = write!(
            out,
            "<text class=\"m c\" x=\"{}\" y=\"{above}\">{:.0}%</text>",
            trim(left + width / 2.0 - 1.0),
            chance * 100.0
        );
    }

    // Temperature: measured, then likely range and forecast.
    let h = &city.hourly;
    let last = city.measured_c.last().copied().flatten();
    let seam = |edge: &Vec<Option<f64>>| -> Vec<Option<(f64, f64)>> {
        std::iter::once(last.map(|t| (x(now), y(t))))
            .chain(
                edge.iter()
                    .enumerate()
                    .map(|(k, v)| v.map(|t| (x(now + 1 + k as Hour), y(t)))),
            )
            .collect()
    };
    let upper = seam(&h.high_c);
    let lower = seam(&h.low_c);
    let mut segment: Vec<usize> = Vec::new();
    let mut band = String::new();
    for k in 0..=upper.len() {
        if k < upper.len() && upper[k].is_some() && lower[k].is_some() {
            segment.push(k);
        } else if segment.len() > 1 {
            band.push_str(&line(
                segment
                    .iter()
                    .map(|&k| upper[k])
                    .chain(segment.iter().rev().map(|&k| lower[k])),
            ));
            band.push('z');
            segment.clear();
        } else {
            segment.clear();
        }
    }
    let _ = write!(out, "<path class=\"b\" d=\"{band}\"/>");
    let measured = line(
        city.measured_c
            .iter()
            .enumerate()
            .map(|(k, v)| v.map(|t| (x(start + k as Hour), y(t)))),
    );
    let _ = write!(
        out,
        "<path class=\"o\" d=\"{measured}\"/><path class=\"f\" d=\"{}\"/>",
        line(seam(&h.temperature_c).into_iter())
    );

    // Only the numbers people look for: now, and the maximum and minimum of each coming day.
    for day in city.daily.iter().skip(1) {
        let hours: Vec<(Hour, f64)> = h
            .temperature_c
            .iter()
            .enumerate()
            .filter_map(|(k, v)| Some((now + 1 + k as Hour, (*v)?)))
            .filter(|(hour, _)| to_local(*hour, tz).date_naive().to_string() == day.date)
            .collect();
        let warmest = hours.iter().max_by(|a, b| a.1.total_cmp(&b.1));
        let coldest = hours.iter().min_by(|a, b| a.1.total_cmp(&b.1));
        // At the edge of a day it is not a peak or a valley, just a line on its way elsewhere.
        let edges = [hours.first(), hours.last()].map(|h| h.map(|h| h.0));
        let mut label = |point: Option<&(Hour, f64)>, value: Option<f64>, offset: f64| {
            let point = point.filter(|p| !edges.contains(&Some(p.0)));
            if let (Some((hour, t)), Some(value)) = (point, value) {
                let at = x(*hour).clamp(LEFT + 12.0, LEFT + PLOT_WIDTH - 12.0);
                let _ = write!(
                    out,
                    "<text class=\"v c\" x=\"{}\" y=\"{}\">{}</text>",
                    trim(at),
                    trim(y(*t) + offset),
                    degrees(value)
                );
            }
        };
        label(warmest, day.max_c, -9.0);
        label(coldest, day.min_c, 18.0);
    }
    if let Some(current) = &city.now {
        if let Some(t) = last.or(Some(current.temperature_c)) {
            let _ = write!(
                out,
                "<circle class=\"fd ring\" stroke-width=\"2\" cx=\"{}\" cy=\"{}\" r=\"5\"/>",
                trim(x(now)),
                trim(y(t))
            );
        }
        let _ = write!(
            out,
            "<text class=\"m e\" x=\"{}\" y=\"20\">now <tspan class=\"v\">{}</tspan></text>",
            LEFT + PLOT_WIDTH,
            degrees(current.temperature_c)
        );
    }
    out
}
