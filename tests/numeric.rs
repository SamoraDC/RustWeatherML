//! The elementary functions written from zero, against the standard library and known values.

use rust_weather_ml::models::numeric::{exp, normal, sigmoid, softplus, Dice};

fn grid(from: f32, to: f32) -> impl Iterator<Item = f32> {
    (0..=20_000).map(move |i| from + (to - from) * i as f32 / 20_000.0)
}

/// Largest relative distance to the same function in double precision.
fn worst(from: f32, to: f32, ours: fn(f32) -> f32, exact: fn(f64) -> f64) -> f64 {
    grid(from, to)
        .map(|x| (f64::from(ours(x)) / exact(f64::from(x)) - 1.0).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_exponential_is_right_to_the_last_digits() {
    let worst = worst(-86.0, 88.0, exp, f64::exp);
    assert!(worst < 3e-7, "{worst:e}");
    assert_eq!(exp(0.0), 1.0);
}

#[test]
fn the_exponential_never_overflows() {
    assert!(exp(1e9).is_finite());
    assert!(exp(-1e9) >= 0.0 && exp(-1e9) < 1e-37);
}

#[test]
fn softplus_and_its_slope_are_right() {
    let plus = worst(-20.0, 20.0, softplus, |x| x.exp().ln_1p());
    let slope = worst(-20.0, 20.0, sigmoid, |x| 1.0 / (1.0 + (-x).exp()));
    assert!(plus < 5e-7 && slope < 5e-7, "{plus:e} {slope:e}");
}

#[test]
fn the_normal_curve_matches_the_tables() {
    for (z, below) in [
        (0.0, 0.5),
        (1.281_551_565_544_6, 0.9),
        (1.959_963_984_540_05, 0.975),
        (-3.0, 0.001_349_898_031_63),
    ] {
        let (density, chance) = normal(z);
        assert!((chance - below).abs() < 2e-7, "{z}: {chance}");
        let exact = (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
        assert!((density / exact - 1.0).abs() < 1e-6, "{z}: {density}");
    }
    assert_eq!(normal(40.0).1, 1.0);
    assert_eq!(normal(-40.0).1, 0.0);
}

#[test]
fn the_cdf_and_the_crps_slope_remain_probabilistic_in_extreme_tails() {
    let mut previous = 0.;
    for i in -78000..=78000 {
        let z = f64::from(i) / 2000.;
        let (density, p) = normal(z);
        let (opposite, q) = normal(-z);
        assert_eq!(density, opposite);
        assert!(density.is_finite() && density >= 0.);
        assert!((0.0..=1.0).contains(&p) && p >= previous, "{z} {p} < {previous}");
        assert!((1. - 2. * p).abs() <= 1.);
        assert!((p + q - 1.).abs() < 1e-15);
        if z.abs() <= 37. {
            let precise = (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
            assert!((density / precise - 1.).abs() < 2e-13);
        }
        if (-37.0..=-2.0).contains(&z) {
            assert!(p > 0. && p < density / (-z));
        }
        previous = p;
    }
    assert!(normal(-5.707).1 > 0.);
    assert!(normal(5.707).1 < 1.);
    assert_eq!(normal(f64::NEG_INFINITY), (0., 0.));
    assert_eq!(normal(f64::INFINITY), (0., 1.));
    let (phi, p) = normal(f64::NAN);
    assert!(phi.is_nan() && p.is_nan());
}

#[test]
fn the_dice_roll_the_published_sequence_of_splitmix64() {
    let mut dice = Dice::new(1_234_567);
    let rolls = [
        6_457_827_717_110_365_317,
        3_203_168_211_198_807_973,
        9_817_491_932_198_370_423,
    ];
    assert_eq!(rolls.map(|_| dice.roll()), rolls);
}

#[test]
fn the_dice_are_fair() {
    let mut dice = Dice::new(1);
    let mut seen = [0; 6];
    (0..60_000).for_each(|_| seen[dice.below(6)] += 1);
    assert!(seen.iter().all(|n| (9_600..10_400).contains(n)), "{seen:?}");
    let mean = (0..60_000).map(|_| f64::from(dice.unit())).sum::<f64>() / 60_000.0;
    assert!((mean - 0.5).abs() < 0.005, "{mean}");
}
