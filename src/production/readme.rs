//! The live block at the top of the README.

use super::{
    alerts::{alerts, AlertKind, WHEN},
    forecast::{CityForecast, Condition, DayForecast, Forecast, SLOT as STEP},
    metrics::{scores, Metrics, WarningScore, OURS, PLAIN, VOTE},
};
use crate::{
    clock::{hour_of, to_local},
    evaluation::{verification::Scoreboard, Chance, Score},
    stations::STATIONS,
};
use anyhow::{bail, Result};
use chrono::{DateTime, Datelike, NaiveDate, Timelike, Utc};
use chrono_tz::Tz;
use std::fmt::Write;

pub const BEGIN: &str = "<!-- BEGIN:LIVE_PREDICTIONS -->";
pub const END: &str = "<!-- END:LIVE_PREDICTIONS -->";
/// Where the job writes the two charts, relative to the repository root.
pub const CHART_BRAZIL: &str = "assets/outlook-brazil.svg";
pub const CHART_WORLD: &str = "assets/outlook-world.svg";

/// Replaces what is between the markers and nothing else.
pub fn rewrite(readme: &str, block: &str) -> Result<String> {
    let (Some(begin), Some(end)) = (readme.find(BEGIN), readme.find(END)) else {
        bail!("README has no {BEGIN} … {END} block");
    };
    if end < begin {
        bail!("README markers are in the wrong order");
    }
    Ok(format!(
        "{}{BEGIN}\n{}\n{}",
        &readme[..begin],
        block.trim_end(),
        &readme[end..]
    ))
}

fn degrees(value: Option<f64>) -> String {
    value.map_or("—".into(), super::degrees)
}

fn percent(value: Option<f64>) -> String {
    value.map_or("—".into(), |p| format!("{:.0}%", p * 100.0))
}

fn icon(condition: Condition) -> &'static str {
    match condition {
        Condition::Clear => "☀️",
        Condition::PartlyCloudy => "⛅",
        Condition::Cloudy => "☁️",
        Condition::Rain => "🌧️",
        Condition::Thunderstorm => "⛈️",
        Condition::Snow => "🌨️",
        Condition::Unknown => "",
    }
}

fn day_cell(day: Option<&DayForecast>) -> String {
    let Some(d) = day else { return "—".into() };
    format!(
        "**{}** / {}<br>{} {}",
        degrees(d.max_c),
        degrees(d.min_c),
        icon(d.condition),
        percent(d.rain_probability)
    )
    .replace("<br> ", "<br>")
}

fn now_cell(city: &CityForecast) -> String {
    let Some(now) = &city.now else { return "—".into() };
    let (_, time) = now.local_time.split_once('T').unwrap_or(("", &now.local_time));
    let approx = if now.measured { "" } else { "≈ " };
    format!(
        "{approx}**{}**&nbsp;{}<br><sub>{time}</sub>",
        degrees(Some(now.temperature_c)),
        icon(now.condition)
    )
    .replace("&nbsp;<br>", "<br>")
}

/// Warnings of a city in one line. Stormy days are listed together, so that a week of
/// summer storms does not push a cold front out of sight.
fn heads_up(city: &CityForecast) -> String {
    let (storms, others): (Vec<_>, Vec<_>) = alerts(&city.daily, city.rained_24h)
        .into_iter()
        .partition(|a| a.kind == AlertKind::Storm);
    let mut notes = Vec::new();
    if !storms.is_empty() {
        let when: Vec<_> = storms.iter().map(|a| WHEN[a.ahead]).collect();
        notes.push(format!("⛈️ storms {}", when.join(", ")));
    }
    notes.extend(others.into_iter().take(2).map(|a| a.text));
    notes.join(" · ").replace("in 2 days", "in&nbsp;2&nbsp;days")
}

pub fn block(forecast: &Forecast, metrics: Option<&Metrics>, live: Option<&Scoreboard>) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "**Updated {}.** Forecast for each city's own calendar day.\n",
        updated(&forecast.generated_at_utc)
    );
    let day = |name: &str| format!("{name}<br><sub>max&nbsp;/&nbsp;min,&nbsp;rain</sub>");
    let _ = writeln!(
        md,
        "| City | Now | {} | {} | {} | Heads-up |\n|:--|:--|:--|:--|:--|:--|",
        day("Today"),
        day("Tomorrow"),
        day("In 2 days")
    );
    for city in &forecast.cities {
        let notes = heads_up(city);
        let _ = writeln!(
            md,
            "| {} **{}** | {} | {} | {} | {} | {notes}{}|",
            city.flag,
            city.label,
            now_cell(city),
            day_cell(city.daily.first()),
            day_cell(city.daily.get(1)),
            day_cell(city.daily.get(2)),
            if notes.is_empty() { "" } else { " " },
        );
    }
    md.push_str(
        "\n<sub>°C and chance of rain at the station (today: from now until midnight). \
         Now is the last station reading, in local time; ≈ marks a model estimate where the station reports late.</sub>\n",
    );
    if !forecast.problems.is_empty() {
        let _ = writeln!(md, "\n> ⚠️ Incomplete run: {}", forecast.problems.join("; "));
    }

    let _ = writeln!(md, "\n### Next 72 hours in Brazil\n\n<img src=\"{CHART_BRAZIL}\" width=\"100%\" alt=\"Temperature and chance of rain in the Brazilian cities\">");
    let _ = writeln!(
        md,
        "\n<details>\n<summary><b>Next 72 hours in the other cities</b></summary>\n\n<img src=\"{CHART_WORLD}\" width=\"100%\" alt=\"Temperature and chance of rain in the other cities\">\n\n</details>"
    );
    md.push_str(&hours(forecast));
    if let Some(m) = metrics {
        md.push_str(&accuracy(m, live));
    }
    md
}

fn updated(stamp: &str) -> String {
    let Ok(time) = stamp.parse::<DateTime<Utc>>() else {
        return stamp.into();
    };
    let brazil = time.with_timezone(&chrono_tz::America::Sao_Paulo);
    format!(
        "{} UTC ({} in São Paulo)",
        time.format("%a %-d %b %Y, %H:%M"),
        brazil.format("%H:%M")
    )
}

/// Every city in one table, a column every three hours.
fn hours(forecast: &Forecast) -> String {
    let mut md = String::from("\n<details>\n<summary><b>Hour by hour, next 24 h</b></summary>\n\n| City |");
    for k in (STEP..=24).step_by(STEP) {
        let _ = write!(md, " +{k} h |");
    }
    let _ = writeln!(md, "\n|:--|{}", ":--|".repeat(24 / STEP));
    for city in &forecast.cities {
        let (Ok(first), Ok(tz)) = (
            city.hourly.first_hour_utc.parse::<DateTime<Utc>>(),
            city.timezone.parse::<Tz>(),
        ) else {
            continue;
        };
        let _ = write!(md, "| {} {} |", city.flag, city.label);
        for k in (STEP - 1..24).step_by(STEP) {
            let local = to_local(hour_of(first) + k as i64, tz);
            let rain = city.hourly.rain_3h.get(k / STEP).copied().flatten();
            let rain = rain.map_or(String::new(), |p| format!(" · {}", percent(Some(p))));
            let _ = write!(
                md,
                " <sub>{:02}h</sub> **{}**{rain} |",
                local.hour(),
                degrees(city.hourly.temperature_c[k])
            );
        }
        md.push('\n');
    }
    md.push_str("\n<sub>Local time · temperature · chance of rain in the three hours up to it</sub>\n\n</details>\n");
    md
}

fn accuracy(metrics: &Metrics, live: Option<&Scoreboard>) -> String {
    let error = |s: Option<Score>| s.map_or("—".into(), |s| format!("{:.1} °C", s.mae));
    let right = |c: Option<Chance>| c.map_or("—".into(), |c| format!("{:.0}%", 100.0 * c.right));
    let mut md = format!(
        "\n### How accurate is it?\n\nAverage error one day ahead, measured at the stations on days the models never saw ({}):\n\n\
         | | Brazil | All {} cities | 7 models averaged, uncorrected |\n|:--|:--|:--|:--|\n",
        period(&metrics.holdout_start, &metrics.holdout_end),
        metrics.by_city.len(),
    );
    for (name, list) in [
        ("Temperature, hour by hour", &metrics.hourly),
        ("Maximum of the day", &metrics.max),
        ("Minimum of the day", &metrics.min),
    ] {
        let (ours, plain) = (scores(list, OURS), scores(list, PLAIN));
        let _ = writeln!(
            md,
            "| {name} | **{}** | **{}** | {} |",
            error(ours[1][0]),
            error(ours[0][0]),
            error(plain[0][0])
        );
    }
    let rain = &metrics.rain.day;
    let (rain, vote) = (scores(rain, OURS), scores(rain, VOTE));
    let _ = writeln!(
        md,
        "| Rainy or dry day, called right | **{}** | **{}** | {} |",
        right(rain[1][0]),
        right(rain[0][0]),
        right(vote[0][0]),
    );
    let [_, two, three] = scores(&metrics.hourly, OURS)[0].map(error);
    let _ = writeln!(
        md,
        "\nHour by hour, the average error is {two} two days ahead and {three} three days ahead."
    );
    if let Some((board, plan)) = live.and_then(|b| b.issues.as_ref().map(|p| (b, p))) {
        let _ = writeln!(
            md,
            "\n**Forecast availability.** This model covered {} of {} scheduled UTC hours. The comparison excludes {} off-cycle runs.",
            board.runs, plan.expected, plan.off_cycle
        );
        if !plan.missing_utc.is_empty() || board.runs != plan.expected {
            md.push_str("\n**Partial coverage.** Scores apply only to available scheduled runs. A model change can also leave gaps.\n");
        }
    }
    if let Some((board, t)) = live
        .map(|b| (b, &b.tomorrow))
        .filter(|(_, t)| t.coverage.iter().any(|a| a.observed > 0))
    {
        let _ = writeln!(
            md,
            "\n**Live check, last 30 days ({} runs):** tomorrow's maximum was off by {} on average ({} if you just say the last complete local day available at issue), \
             the minimum by {} ({}), and rain or dry was right {} of the time ({}). The paired counts for highs, lows and rain were {} of {}, {} of {} and {} of {} observations.",
            board.runs,
            error(t.max),
            error(t.max_last_complete_day),
            error(t.min),
            error(t.min_last_complete_day),
            right(t.rain),
            right(t.rain_last_complete_day),
            t.coverage[0].paired,t.coverage[0].observed,
            t.coverage[1].paired,t.coverage[1].observed,
            t.coverage[2].paired,t.coverage[2].observed,
        );
        let omitted = t.coverage.map(|a| a.omitted());
        if omitted.iter().any(|&n| n > 0) {
            let [hi, lo, rain] = omitted;
            let _ = writeln!(
                md,
                "\n**Incomplete live comparison.** For targets with a reference, the counts of missing forecasts were {hi} for maximum temperature, {lo} for minimum temperature and {rain} for rain. Averages cover only the paired cases."
            );
        }
    }
    md.push_str(&warnings(&metrics.warnings));
    md.push_str("\n<details>\n<summary><b>Error by city</b></summary>\n\n| City | Average error, one day ahead | Hours within 2 °C |\n|:--|:--|:--|\n");
    for (station, s) in STATIONS.iter().zip(&metrics.by_city) {
        let close = s.map_or("—".into(), |s| format!("{:.0}%", 100.0 * s.within_2c));
        let _ = writeln!(md, "| {} {} | {} | {close} |", station.flag, station.label, error(*s));
    }
    md.push_str("\n</details>\n");
    md
}

/// How often each kind of heads-up was right, for the next day and all cities.
fn warnings(scores: &[WarningScore]) -> String {
    let mut md = String::from(
        "\n<details>\n<summary><b>How good are the heads-ups?</b></summary>\n\nSame days, one day ahead, all cities:\n\n\
         | | Happened | Announced the day before | False alarms |\n|:--|:--|:--|:--|\n",
    );
    for w in scores {
        let name = match w.kind {
            AlertKind::Storm => "⛈️ Storm at the station",
            AlertKind::Cooling => "📉 5 °C or more colder than the day before",
            AlertKind::Warming => "📈 5 °C or more warmer than the day before",
            AlertKind::RainReturns => "🌧️ Rain after a dry day",
        };
        let s = w.scores[0][0];
        let share = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
        let wrong = s.issued - s.right;
        let _ = writeln!(
            md,
            "| {name} | {} | {} ({:.0}%) | {wrong} of {} ({:.0}%) |",
            s.events,
            s.caught,
            share(s.caught, s.events),
            s.issued,
            share(wrong, s.issued),
        );
    }
    md.push_str("\n</details>\n");
    md
}

/// "15 Apr to 22 Dec 2026"
fn period(start: &str, end: &str) -> String {
    match (start.parse::<NaiveDate>(), end.parse::<NaiveDate>()) {
        (Ok(a), Ok(b)) if a.year() == b.year() => format!("{} to {}", a.format("%-d %b"), b.format("%-d %b %Y")),
        (Ok(a), Ok(b)) => format!("{} to {}", a.format("%-d %b %Y"), b.format("%-d %b %Y")),
        _ => format!("{start} to {end}"),
    }
}
