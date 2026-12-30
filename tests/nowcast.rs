//! The hours right after a station report.
#![cfg(feature = "train")]

use rust_weather_ml::{
    models::numeric::Dice,
    training::nowcast::{fit, Record},
};

/// Errors that keep 80 % of themselves from one hour to the next, for some cities and `days` days.
fn persistent(days: usize) -> Vec<Record> {
    let mut dice = Dice::new(3);
    let mut noise = || (0..12).map(|_| dice.unit()).sum::<f32>() - 6.0;
    let city = |_| {
        let mut e = 0.0;
        let errors: Vec<f32> = (0..24 * days)
            .map(|_| {
                e = 0.8 * e + 0.6 * noise();
                e
            })
            .collect();
        Record {
            errors,
            solar: (0..24 * days).map(|h| h % 24).collect(),
        }
    };
    (0..6).map(city).collect()
}

#[test]
fn an_error_that_fades_is_followed_as_it_fades() {
    let cities = persistent(400);
    let nowcast = fit(&cities);
    let mut errors = vec![0.0; 48];
    errors[40] = 2.0;
    for ahead in [1, 3, 6, 12] {
        let (shift, left) = nowcast.after(&errors, 40, 40 % 24, ahead);
        let kept = 0.8f32.powi(ahead as i32);
        assert!(
            (shift - 2.0 * kept).abs() < 0.2,
            "{ahead} h: {shift} instead of {}",
            2.0 * kept
        );
        assert!((left - (1.0 - kept * kept).sqrt()).abs() < 0.03, "{ahead} h: {left}");
    }
}

#[test]
fn the_measured_hour_is_certain_and_the_day_after_is_left_alone() {
    let nowcast = fit(&persistent(60));
    let mut errors = vec![0.3; 60];
    errors[50] = -1.7;
    assert_eq!(nowcast.after(&errors, 50, 2, 0), (-1.7, 0.0));
    assert_eq!(nowcast.after(&errors, 50, 2, 25), (0.0, 1.0));
}

/// The station is always two degrees too warm at 15 h and right at every other hour.
#[test]
fn yesterday_at_the_same_hour_counts_too() {
    let hours = 24 * 200;
    let mut dice = Dice::new(9);
    let errors: Vec<f32> = (0..hours)
        .map(|h| if h % 24 == 15 { 2.0 } else { 0.2 * dice.unit() - 0.1 })
        .collect();
    let nowcast = fit(&[Record {
        errors: errors.clone(),
        solar: (0..hours).map(|h| h % 24).collect(),
    }]);
    let now = 24 * 100 + 9;
    let (at_three, _) = nowcast.after(&errors, now, 9, 6);
    let (at_two, _) = nowcast.after(&errors, now, 9, 5);
    assert!(
        (at_three - 2.0).abs() < 0.3 && at_two.abs() < 0.3,
        "{at_three} and {at_two}"
    );
}

#[test]
fn errors_after_the_report_are_never_read_and_holes_are_accepted() {
    let nowcast = fit(&persistent(60));
    let mut errors: Vec<f32> = (0..72).map(|h| (h as f32).sin()).collect();
    (10..20).for_each(|h| errors[h] = f32::NAN);
    let before = nowcast.after(&errors, 30, 6, 4);
    errors[31..].fill(9.0);
    assert_eq!(nowcast.after(&errors, 30, 6, 4), before);
    assert!(before.0.is_finite());
    let lonely = [f32::NAN, f32::NAN, 1.0];
    let (shift, _) = nowcast.after(&lonely, 2, 2, 1);
    assert!(shift > 0.3 && shift < 1.2, "{shift}");
}

#[test]
fn without_an_observed_residual_the_filter_is_the_identity() {
    for x in [f32::NAN, 0.0] {
        let r = Record {
            errors: vec![x; 128],
            solar: (0..128).map(|h| h % 24).collect(),
        };
        let model = fit(&[r]);
        assert_eq!(model.after(&[3.], 0, 0, 4), (0., 1.));
        assert!(model.weights.iter().flatten().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn delay_filters_each_source_and_in_sample_fit_cannot_shrink_the_first_block() {
    use rust_weather_ml::training::nowcast::fit_forward;
    let records = persistent(48);
    let now = fit_forward(&records, &[1, 1, 1, 1, 1, 24], 0).unwrap();
    let fast = fit_forward(&records[..5], &[1; 5], 0).unwrap();
    assert_eq!(&now.weights[..23], &fast.weights[..23]);
    assert_eq!(&now.left[..23], &fast.left[..23]);
    assert_ne!(now.weights[23], fast.weights[23]);
    assert!(fit_forward(&records, &[1], 0).is_err());
    assert!(fit_forward(&records, &[1; 6], 1).is_err());
    let short = persistent(6);
    let cold = fit_forward(&short, &[1; 6], 0).unwrap();
    assert!(cold.left.iter().all(|&scale| scale == 1.));
    assert!(cold.weights[0].iter().any(|w| w[0] != 0.));
}
