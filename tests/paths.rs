//! Possible days: what a forecast and the errors of past days say about the maximum and the minimum.

use rust_weather_ml::{
    features::daily::Extreme,
    models::{paths::Paths, workshop::Estimate},
};

fn day(hours: usize, f: impl Fn(usize) -> (f32, f32)) -> Vec<Estimate> {
    (0..hours)
        .map(f)
        .map(|(value, spread)| Estimate { value, spread })
        .collect()
}

/// One possible day for each error, the same all day long.
fn steady(errors: impl Iterator<Item = f32>) -> Paths {
    Paths::new(errors.map(|e| [e; 24]).collect())
}

#[test]
fn a_flat_day_moves_with_its_errors() {
    let paths = steady((0..=100).map(|k| (k as f32 - 50.0) / 25.0));
    let flat = day(24, |_| (20.0, 1.5));
    for side in Extreme::BOTH {
        let [low, middle, high] = paths.extreme(&flat, side);
        assert!(
            (low - (20.0 - 1.6 * 1.5)).abs() < 1e-5 && (middle - 20.0).abs() < 1e-5,
            "{low} {middle}"
        );
        assert!((high - (20.0 + 1.6 * 1.5)).abs() < 1e-5, "{high}");
    }
}

/// The highest of many uncertain hours is above the highest forecast: this is the surplus that a plain maximum misses.
#[test]
fn the_maximum_of_uncertain_hours_exceeds_the_largest_forecast() {
    // In every possible day another hour is one spread too warm.
    let days = (0..24)
        .map(|warm| std::array::from_fn(|h| f32::from(h == warm)))
        .collect();
    let paths = Paths::new(days);
    let flat = day(24, |_| (20.0, 2.0));
    assert_eq!(paths.extreme(&flat, Extreme::Max), [22.0; 3]);
    assert_eq!(paths.extreme(&flat, Extreme::Min), [20.0; 3]);
}

#[test]
fn what_was_measured_is_no_longer_uncertain() {
    let paths = steady([-1.0, 0.0, 1.0].into_iter());
    // 31 °C at two in the afternoon, evening still ahead.
    let today = day(24, |h| if h <= 14 { (17.0 + h as f32, 0.0) } else { (27.0, 1.0) });
    assert_eq!(paths.extreme(&today, Extreme::Max), [31.0; 3]);
    let [low, middle, high] = paths.extreme(&today, Extreme::Min);
    assert_eq!([low, middle, high], [17.0; 3]);
    // Without any past day the forecast speaks alone.
    assert_eq!(Paths::new(Vec::new()).extreme(&today, Extreme::Max), [31.0; 3]);
}

#[test]
fn days_of_23_and_25_hours_and_holes_are_accepted_but_half_a_day_is_not() {
    let paths = steady([-1.0, 0.0, 1.0].into_iter());
    for hours in [23, 25] {
        let [_, middle, _] = paths.extreme(&day(hours, |h| (h as f32, 1.0)), Extreme::Max);
        assert_eq!(middle, hours as f32 - 1.0);
    }
    let holes = day(24, |h| {
        if h % 8 == 0 {
            (f32::NAN, f32::NAN)
        } else {
            (h as f32, 1.0)
        }
    });
    assert_eq!(paths.extreme(&holes, Extreme::Max)[1], 23.0);
    let half = day(24, |h| if h < 12 { (f32::NAN, f32::NAN) } else { (h as f32, 1.0) });
    assert!(paths.extreme(&half, Extreme::Max)[1].is_nan());
}

#[test]
fn a_long_list_of_days_is_thinned_evenly() {
    let all: Vec<[f32; 24]> = (0..1000).map(|k| [k as f32; 24]).collect();
    let paths = Paths::new(all);
    assert_eq!(paths.len(), 200);
    let [low, middle, high] = paths.extreme(&day(24, |_| (0.0, 1.0)), Extreme::Max);
    assert!((low - 99.5).abs() < 2.0 && (middle - 497.5).abs() < 2.0 && (high - 895.5).abs() < 2.0);
}
