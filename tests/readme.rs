//! The README block people actually read.

mod common;

use common::{metrics, sample};
use rust_weather_ml::{
    evaluation::{
        verification::{Scoreboard, TomorrowScore},
        Chance, Score,
    },
    production::{
        alerts::{alerts, AlertKind},
        readme::{block, rewrite, BEGIN, END},
    },
};

fn visible(text: &str) -> &str {
    text.split("<details>").next().unwrap()
}

#[test]
fn the_first_table_answers_now_today_and_tomorrow_for_every_city() {
    let f = sample();
    let text = block(&f, None, None);
    let rows: Vec<&str> = visible(&text)
        .lines()
        .filter(|l| l.starts_with("| 🇧🇷") || l.contains("**Tokyo**") || l.contains("**Dubai**"))
        .collect();
    assert_eq!(rows.len(), 6);
    assert!(rows[0].contains("**São Paulo**"), "Brazil comes first: {}", rows[0]);
    // Temperature on the first line of each cell, sky and chance of rain on the second.
    let cells: Vec<&str> = rows[0].split(" | ").collect();
    assert_eq!(cells[1], "**29°**&nbsp;⛅<br><sub>17:00</sub>");
    assert_eq!(cells[2], "**30°** / 20°<br>⛅ 20%");
    assert_eq!(cells[3], "**30°** / 20°<br>⛅ 45%");
    let header = visible(&text).lines().find(|l| l.starts_with("| City")).unwrap();
    assert_eq!(header.matches("max&nbsp;/&nbsp;min,&nbsp;rain").count(), 3, "{header}");
    let table_start = visible(&text).lines().position(|l| l.starts_with("| City")).unwrap();
    assert!(table_start < 6, "nothing pushes the forecast down");
}

#[test]
fn estimates_are_never_passed_off_as_measurements() {
    let text = block(&sample(), None, None);
    let oslo = text.lines().find(|l| l.contains("**Oslo**")).unwrap();
    assert!(oslo.contains("≈"), "{oslo}");
    assert!(!text.lines().find(|l| l.contains("**Berlin**")).unwrap().contains("≈"));
}

#[test]
fn cold_and_missing_values_are_readable() {
    let mut f = sample();
    f.cities[7].daily[1].min_c = Some(-3.4);
    f.cities[7].daily[2].max_c = None;
    f.cities[7].now = None;
    let text = block(&f, None, None);
    let row = text.lines().find(|l| l.contains("**Berlin**")).unwrap();
    assert!(row.contains("−3°"), "{row}");
    assert!(!row.contains("NaN") && !row.contains("None") && row.contains("—"));
}

#[test]
fn sources_that_failed_are_disclosed() {
    let mut f = sample();
    assert!(!block(&f, None, None).contains("Incomplete"));
    f.problems.push("live forecasts (gfs): timeout".into());
    assert!(block(&f, None, None).contains("Incomplete run: live forecasts (gfs): timeout"));
}

#[test]
fn only_the_live_block_is_rewritten() {
    let page = format!("# Title\n\n{BEGIN}\nold\n{END}\n\n## About\ntext\n");
    let once = rewrite(&page, "new").unwrap();
    assert_eq!(once, format!("# Title\n\n{BEGIN}\nnew\n{END}\n\n## About\ntext\n"));
    assert_eq!(rewrite(&once, "new").unwrap(), once);
    assert!(rewrite("# no markers", "x").is_err());
    assert!(rewrite(&format!("{END}{BEGIN}"), "x").is_err());
}

#[test]
fn a_sharp_change_is_announced_with_its_size_and_day() {
    let mut c = sample().cities.remove(0);
    assert!(alerts(&c.daily, c.rained_24h).is_empty());
    c.daily[2].max_c = Some(c.daily[1].max_c.unwrap() - 7.6);
    let a = alerts(&c.daily, c.rained_24h);
    assert_eq!((a.len(), a[0].kind), (1, AlertKind::Cooling));
    assert_eq!(a[0].ahead, 2);
    assert!(
        a[0].text.contains("−8°") && a[0].text.contains("in 2 days"),
        "{}",
        a[0].text
    );
    c.daily[2].max_c = Some(c.daily[1].max_c.unwrap() + 5.0);
    assert_eq!(alerts(&c.daily, c.rained_24h)[0].kind, AlertKind::Warming);
}

#[test]
fn rain_only_returns_after_a_dry_spell() {
    // Late in the evening little of today is left, so its chance is low even on a wet day.
    let mut c = sample().cities.remove(0);
    c.daily[0].rain_probability = Some(0.05);
    c.daily[1].rain_probability = Some(0.8);
    c.rained_24h = Some(true);
    assert!(alerts(&c.daily, c.rained_24h).is_empty());
    c.rained_24h = Some(false);
    let a = alerts(&c.daily, c.rained_24h);
    assert_eq!((a.len(), a[0].kind), (1, AlertKind::RainReturns));
    assert!(a[0].text.contains("tomorrow"));
}

#[test]
fn several_stormy_days_share_one_note_and_never_hide_a_cold_front() {
    let mut f = sample();
    let c = &mut f.cities[0];
    c.daily[0].thunder_probability = Some(0.4);
    c.daily[1].thunder_probability = Some(0.6);
    c.daily[2].max_c = Some(c.daily[1].max_c.unwrap() - 8.0);
    let text = block(&f, None, None);
    let row = text.lines().find(|l| l.contains("**São Paulo**")).unwrap();
    assert!(
        row.ends_with("| ⛈️ storms today, tomorrow · 📉 −8° in&nbsp;2&nbsp;days |"),
        "{row}"
    );
}

#[test]
fn storms_come_before_everything_else() {
    let mut c = sample().cities.remove(0);
    c.daily[1].max_c = Some(c.daily[0].max_c.unwrap() - 6.0);
    c.daily[1].thunder_probability = Some(0.8);
    let kinds: Vec<_> = alerts(&c.daily, c.rained_24h).iter().map(|a| a.kind).collect();
    assert_eq!(kinds[0], AlertKind::Storm);
    assert!(kinds.contains(&AlertKind::Cooling));
    assert!(block(&sample(), None, None)
        .lines()
        .find(|l| l.contains("**São Paulo**"))
        .unwrap()
        .ends_with("| |"));
}

#[test]
fn accuracy_is_told_for_the_numbers_people_read() {
    let text = block(&sample(), Some(&metrics()), None);
    let row = |start: &str| {
        text.lines()
            .find(|l| l.starts_with(start))
            .unwrap_or_else(|| panic!("no {start}"))
            .to_string()
    };
    assert_eq!(
        row("| Temperature, hour by hour"),
        "| Temperature, hour by hour | **1.0 °C** | **0.8 °C** | 1.2 °C |"
    );
    assert_eq!(
        row("| Maximum of the day"),
        "| Maximum of the day | **0.9 °C** | **0.7 °C** | 1.3 °C |"
    );
    assert_eq!(
        row("| Minimum of the day"),
        "| Minimum of the day | **0.7 °C** | **0.5 °C** | 1.0 °C |"
    );
    assert_eq!(
        row("| Rainy or dry day"),
        "| Rainy or dry day, called right | **83%** | **85%** | 78% |"
    );
    assert!(text.contains("15 Apr to 22 Dec 2026"));
    assert!(text.contains("0.9 °C two days ahead and 1.0 °C three days ahead"));
    assert!(text.contains("| 🇧🇷 São Paulo | 0.5 °C | 90% |"), "error of each city");
    assert!(!text.contains("Live check"), "nothing has been verified yet");
    assert_eq!(
        row("| 📉 5 °C or more colder"),
        "| 📉 5 °C or more colder than the day before | 40 | 30 (75%) | 6 of 36 (17%) |"
    );
}

#[test]
fn the_live_check_compares_tomorrow_with_last_complete_day() {
    let score = |mae: f64| {
        Some(Score {
            n: 90,
            mae,
            rmse: mae,
            bias: 0.0,
            within_2c: 0.9,
        })
    };
    let chance = |right: f64| {
        Some(Chance {
            n: 90,
            frequency: 0.4,
            brier: 0.1,
            right,
        })
    };
    let board = Scoreboard {
        issues: None,
        runs: 12,
        with_recorded_reference: 12,
        by_lead: Vec::new(),
        by_city: Vec::new(),
        tomorrow: TomorrowScore {
            coverage: [rust_weather_ml::evaluation::verification::Availability {
                already_seen: 0,
                observed: 98,
                issued: 95,
                reference: 91,
                paired: 90,
            }; 3],
            max: score(0.94),
            max_last_complete_day: score(2.31),
            min: score(0.66),
            min_last_complete_day: score(1.72),
            rain: chance(0.84),
            rain_last_complete_day: chance(0.71),
        },
    };
    let text = block(&sample(), Some(&metrics()), Some(&board));
    assert!(text.contains("Incomplete live comparison"));
    assert!(text.contains("1 for maximum temperature, 1 for minimum temperature and 1 for rain"));
    let line = text.lines().find(|l| l.contains("Live check")).unwrap();
    for part in [
        "0.9 °C",
        "2.3 °C",
        "0.7 °C",
        "1.7 °C",
        "84%",
        "71%",
        "12 runs",
        "90 of 98",
        "last complete local day",
    ] {
        assert!(line.contains(part), "{part} is missing in: {line}");
    }
}
