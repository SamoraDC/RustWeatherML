//! The SVG outlook embedded in the README.

mod common;

use common::sample;
use rust_weather_ml::production::charts::outlook;

#[test]
fn every_city_gets_a_panel_with_its_name_and_daily_extremes() {
    let f = sample();
    let svg = outlook(&f.cities[..4]);
    for c in &f.cities[..4] {
        assert!(svg.contains(&format!(">{}<", c.label)), "{} is missing", c.label);
    }
    let tomorrow = &f.cities[0].daily[1];
    assert!(svg.contains(&format!(">{:.0}°<", tomorrow.max_c.unwrap())));
    assert!(svg.contains(&format!(">{:.0}°<", tomorrow.min_c.unwrap())));
}

#[test]
fn missing_values_leave_gaps_instead_of_broken_shapes() {
    let mut f = sample();
    f.cities[0].hourly.temperature_c[10..20].fill(None);
    f.cities[0].hourly.low_c[10..20].fill(None);
    f.cities[0].measured_c.fill(None);
    f.cities[0].now = None;
    f.cities[1].hourly.temperature_c.fill(None);
    let svg = outlook(&f.cities[..2]);
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    assert!(svg.contains(&format!(">{}<", f.cities[1].label)));
}

#[test]
fn degrees_are_written_as_in_the_table() {
    let mut f = sample();
    let city = &mut f.cities[8]; // Oslo, close to freezing
    let h = &mut city.hourly;
    for list in [&mut h.temperature_c, &mut h.low_c, &mut h.high_c, &mut city.measured_c] {
        list.iter_mut().flatten().for_each(|t| *t -= 18.0);
    }
    (city.daily[1].max_c, city.daily[1].min_c) = (Some(12.5), Some(-0.4));
    (city.daily[2].max_c, city.daily[2].min_c) = (Some(4.0), Some(-6.0));
    let svg = outlook(&f.cities[8..9]);
    assert!(svg.contains(">13°<"), "12.5 rounds up, as in the table");
    assert!(svg.contains(">0°<") && !svg.contains("-0°"));
    let ticks: Vec<&str> = svg
        .split("m e\"")
        .skip(1)
        .filter_map(|t| t.split(['>', '<']).nth(1))
        .collect();
    assert!(
        ticks.contains(&"−5°") && !svg.contains(">-"),
        "real minus signs: {ticks:?}"
    );
}

#[test]
fn only_real_peaks_and_valleys_are_labelled() {
    // A front: colder every hour for three days. The extremes sit at midnight, where the
    // maximum of one day and the minimum of the day before would be drawn over each other.
    let mut f = sample();
    let falling = |k: usize| Some(30.0 - 0.3 * k as f64);
    let hourly = &mut f.cities[0].hourly;
    hourly.temperature_c = (0..72).map(falling).collect();
    let labels = |f: &rust_weather_ml::production::forecast::Forecast, n: usize| {
        outlook(&f.cities[n..=n]).matches("class=\"v c\"").count()
    };
    assert_eq!(labels(&f, 0), 0);
    assert_eq!(labels(&f, 1), 4, "maximum and minimum of two ordinary days");
}

#[test]
fn the_image_is_small_and_follows_the_reader_theme() {
    let svg = outlook(&sample().cities[..4]);
    assert!(svg.len() < 24_000, "{} bytes", svg.len());
    assert!(svg.contains("prefers-color-scheme:dark"));
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert_eq!(svg.matches("<g ").count(), svg.matches("</g>").count());
}
