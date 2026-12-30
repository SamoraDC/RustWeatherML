#![cfg(feature = "train")]
use rust_weather_ml::models::gbdt::{fit, fit_rows, fit_with_reference, Columns, Loss, Params};

fn stump() -> Params {
    Params {
        trees: 1,
        leaves: 2,
        learning_rate: 1.0,
        rows: 1.0,
        columns: 1.0,
        min_leaf: 1.,
        l2: 0.,
    }
}

#[test]
fn finite_cut_includes_equality_on_the_right_and_the_learned_missing_route() {
    let mut x = Columns::with_capacity(6, 1);
    for v in [-1., 0., 1., 1., 2., f32::NAN] {
        x.push(&[v]);
    }
    for missing in [1., 9.] {
        let m = fit(&x, &[1., 1., 9., 9., 9., missing], &stump(), Loss::Squared);
        assert_eq!(m.predict(&[1.]), 9.);
        assert_eq!(m.predict(&[0.999]), 1.);
        assert_eq!(m.predict(&[f32::NAN]), missing as f32);
    }
}

#[test]
fn missing_is_informative_even_when_every_observed_value_is_the_same() {
    let mut x = Columns::with_capacity(4, 2);
    for v in [0., -0., f32::NAN, f32::NAN] {
        x.push(&[v, f32::NAN]);
    }
    let m = fit(&x, &[3., 3., -1., -1.], &stump(), Loss::Squared);
    assert_eq!(m.predict(&[0., f32::NAN]), 3.);
    assert_eq!(m.predict(&[f32::NAN, 100.]), -1.);
}

#[test]
fn new_rows_cannot_shift_bins_or_the_intercept_or_the_pseudo_residuals() {
    let make = |future| {
        let mut x = Columns::with_capacity(2000, 1);
        let y: Vec<_> = (0..2000)
            .map(|i| {
                let v = if i < 500 { i as f32 } else { future };
                x.push(&[v]);
                (1.23 * f64::from(v)).sin()
            })
            .collect();
        let rows: Vec<u32> = (0..500).collect();
        let p = Params {
            trees: 10,
            leaves: 7,
            learning_rate: 0.1,
            rows: 0.7,
            ..stump()
        };
        let f = fit_rows(&x, &y, &rows, &p, Loss::Squared);
        serde_json::to_string(&f).unwrap()
    };
    assert_eq!(make(-1e6), make(f32::NAN));
    assert_eq!(make(1e6), make(1e6));
}

#[test]
fn l2_shrinks_the_leaf_and_minimum_curvature_can_forbid_splitting() {
    let mut x = Columns::with_capacity(4, 1);
    for v in [1., 1., 2., 2.] {
        x.push(&[v]);
    }
    let y = [-2., -2., 2., 2.];
    let p = Params { l2: 2., ..stump() };
    assert_eq!(fit(&x, &y, &p, Loss::Squared).predict(&[2.]), 1.);
    assert_eq!(fit(&x, &[0., 0., 1., 1.], &p, Loss::Logistic).predict(&[2.]), 0.);
    let pure = fit(&x, &[0.; 4], &p, Loss::Logistic).predict(&[2.]);
    assert!(pure.is_finite() && pure < -10.);
}

#[test]
fn quantized_and_raw_logistic_scores_match_after_packing_on_several_threads() {
    let mut x = Columns::with_capacity(10000, 4);
    let y: Vec<_> = (0..10000)
        .map(|i| {
            x.push(&[
                i as f32,
                (i % 7) as f32,
                if i % 8 == 0 { f32::NAN } else { (i % 17) as f32 },
                (i % 11) as f32,
            ]);
            f64::from((i % 11 < 4 || i % 8 == 0) as u8)
        })
        .collect();
    let build = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                fit_with_reference(
                    &x,
                    &y,
                    &Params {
                        trees: 16,
                        min_leaf: 10.,
                        leaves: 9,
                        ..Default::default()
                    },
                    Loss::Logistic,
                )
            })
    };
    let (model, scores) = build(1);
    let bytes = serde_json::to_vec(&model).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&build(2).0).unwrap());
    let copy: rust_weather_ml::models::gbdt::Forest = serde_json::from_slice(&bytes).unwrap();
    for (i, s) in scores.iter().enumerate() {
        assert_eq!(copy.predict(&x.row(i)), *s as f32);
    }
}

#[test]
fn rare_event_quadratic_gain_can_increase_log_loss() {
    use rust_weather_ml::models::gbdt::fit_with_audit;
    let mut x = Columns::with_capacity(10000, 1);
    let mut y = vec![0.; 10000];
    y[0] = 1.;
    for i in 0..10000 {
        x.push(&[if i < 2 { 1. } else { 0. }]);
    }
    let config = Params {
        learning_rate: 0.05,
        min_leaf: 0.00001,
        ..stump()
    };
    let (model, audit) = fit_with_audit(&x, &y, &config, Loss::Logistic);
    assert_eq!(audit.logistic_leaves, 2);
    // The sufficient bound also rejects the safe negative step of the
    // all-zero background leaf when p is tiny. It is conservative.
    assert_eq!(audit.reduced_steps, 2);
    assert_eq!(audit.suppressed_steps, 0);
    let b = f64::from((1_f64 / 9999.).ln() as f32);
    let p = 1. / (1. + (-b).exp());
    let rate = f64::from(config.learning_rate);
    let g = 1. - 2. * p;
    let q = 2. * p * (1. - p);
    let z = f64::from((rate * g / q) as f32);
    let bg = f64::from((-rate / (1. - p)) as f32);
    let logistic = |u: f64| u.max(0.) + (-u.abs()).exp().ln_1p();
    let loss = |a: f64, c: f64| logistic(-a) + logistic(a) + 9998. * logistic(c);
    let before = loss(b, b);
    let unguarded = loss(b + z, b + bg);
    let after = loss(f64::from(model.predict(&[1.])), f64::from(model.predict(&[0.])));
    eprintln!("rare logistic initial={before} unguarded={unguarded} guarded={after} {audit:?}");
    assert!(2. * g * z - q * z * z > 0.);
    assert!(9998. * bg * bg > 8. * (-9998. * p) * bg);
    let rare = (b + f64::from((2. * g) as f32)) as f32;
    let common = (b + f64::from((-4. * p) as f32)) as f32;
    assert_eq!(model.predict(&[1.]), rare);
    assert_eq!(model.predict(&[0.]), common);
    assert!(unguarded > 200. && after < before);
    assert!(after > loss(f64::from(rare), b + bg));
    let (other, score) = fit_with_reference(&x, &y, &config, Loss::Logistic);
    assert_eq!(other.predict(&[1.]), score[0] as f32);
    assert_eq!(other.predict(&[0.]), score[2] as f32);
    assert_eq!(other.predict(&[1.]), model.predict(&[1.]));
}
