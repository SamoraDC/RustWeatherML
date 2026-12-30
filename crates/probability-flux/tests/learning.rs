use probability_flux::{Clock, Error, Input, Model, Outcome, Pilot, Schema, Stamp, Trainer, BUDGET, CELLS, RIDGE};

fn schema() -> Schema {
    Schema::new(&["bias", "contrast"]).unwrap()
}
fn stamp(i: i64) -> Stamp {
    Stamp {
        series: 9,
        valid: 2 * i + 2,
        issued: 2 * i + 1,
        received: 2 * i,
        clock: Clock::Receipts,
    }
}
fn report(i: i64, y: f64) -> Outcome {
    Outcome {
        series: 9,
        valid: 2 * i + 2,
        received: 2 * i + 3,
        value: y,
    }
}
fn example(i: i64) -> (Pilot, [f64; 2], f64, f64) {
    let x = if i % 2 == 0 { -1. } else { 1. };
    let m = 7. + (0.14 * i as f64).sin();
    let sd = 1. + 0.1 * (0.07 * i as f64).cos();
    let y = m + 0.59 * x + 0.85 * (1.42 * i as f64).sin();
    (Pilot::new(m, sd).unwrap(), [1., x], y, (1 + i % 5) as f64)
}
fn trained() -> (Model, probability_flux::Report) {
    let s = schema();
    let mut trainer = Trainer::new(s.clone(), 600, Clock::Receipts);
    for i in 0..250 {
        let (base, x, y, w) = example(i);
        let case = Input::new(&s, stamp(i), base, &x).unwrap();
        trainer.observe(case, report(i, y), w).unwrap();
    }
    trainer.fit().unwrap()
}
#[test]
fn compressed_objective_matches_rowwise_crps_and_fits_a_conditional_asymmetry() {
    let (model, info) = trained();
    assert!(info.steps > 0 && info.final_crps < 0.95 * info.initial_crps);
    assert!(info.budget <= BUDGET + 1e-12);
    let mut total = 0.;
    let mut before = 0.;
    for i in 0..250 {
        let (pilot, x, y, w) = example(i);
        let case = Input::new(model.schema(), stamp(400 + i), pilot, &x).unwrap();
        let f = model.forecast(case).unwrap();
        assert!(x[1] * (f.median() - pilot.center()) > 0.);
        total += w * f.crps(y).unwrap();
        before += w * pilot.baseline().crps(y).unwrap();
    }
    let penalty = model.profiles().iter().flatten().map(|x| x * x).sum::<f64>() * RIDGE / (CELLS as f64);
    assert!((before / info.weight - info.initial_crps).abs() < 1e-12);
    assert!((total / info.weight - info.final_crps).abs() < 1e-12);
    assert!((total / info.weight + penalty - info.penalized_loss).abs() < 1e-12);
    assert_eq!(info.observations, 250);
    assert!(info.gap >= 0. && info.gap < 0.001);
}
#[test]
fn independent_midpoint_integration_in_physical_units() {
    let (model, _) = trained();
    // Integrate CDF^2 left of the observation, (1-CDF)^2 to the right.
    // Split there to avoid discretizing the observation step across a cell.
    for i in [13, 24] {
        let (p, x, _, _) = example(i);
        let f = model
            .forecast(Input::new(model.schema(), stamp(408), p, &x).unwrap())
            .unwrap();
        let mut moments = 0.;
        let left = p.center() - 34. * p.scale();
        let right = p.center() + 34. * p.scale();
        for val in [-4., -1., 0., 0.5, 3.8] {
            let y = p.center() + val * p.scale();
            let mut exact = 0.;
            for (a, b, c) in [(left, y, 0.), (y, right, 1.)] {
                let step = (b - a) / 160_000.;
                for j in 0..160_000 {
                    let t = a + (j as f64 + 0.5) * step;
                    let q = f.cdf(t).unwrap();
                    exact += step * (q - c).powi(2);
                    if val == 0. {
                        moments += step * (c - q);
                    }
                }
            }
            assert!((f.crps(y).unwrap() - exact).abs() < 2e-8, "{y} {exact}");
        }
        assert!((f.mean() - p.center() - moments).abs() < 2e-8);
    }
}
#[test]
fn bounded_ratios_in_unseen_corners_and_reloaded_model() {
    let (model, _) = trained();
    let bytes = model.to_bytes();
    let copy = Model::from_bytes(&bytes).unwrap();
    assert_eq!(copy.to_bytes(), bytes);
    assert_eq!(trained().0.to_bytes(), bytes);
    for i in -15..=15 {
        for j in -15..=15 {
            let v = [i as f64 / 15., j as f64 / 15.];
            let p = Pilot::new(18., 4.).unwrap();
            let case = Input::new(model.schema(), stamp(301), p, &v).unwrap();
            let f = copy.forecast(case).unwrap();
            assert_eq!(model.forecast(case).unwrap().boundaries(), f.boundaries());
            let b = f.boundaries();
            assert_eq!((b[0], b[CELLS]), (0., 1.));
            assert!(b.windows(2).all(|q| q[0] < q[1]));
            for ratio in f.density_ratios() {
                assert!((ratio - 1.).abs() <= BUDGET + 1e-11)
            }
            assert!((f.median() - p.center()).abs() <= p.scale() * (1. + 2. * BUDGET).ln() + 1e-12);
            for a in [0.0001, 0.025, 0.1, 0.25, 0.5, 0.9, 0.975, 0.9999] {
                let quantile = f.quantile(a).unwrap();
                assert!((f.cdf(quantile).unwrap() - a).abs() < 1e-12);
                let diff = quantile - p.baseline().quantile(a).unwrap();
                assert!(diff.abs() <= p.scale() * ((1. + BUDGET) / (1. - BUDGET)).ln() + 1e-11);
            }
        }
    }
}
#[test]
fn input_clock_coverage_and_cutoff() {
    let names = schema();
    let mut learn = Trainer::new(names.clone(), 101, Clock::Receipts);
    let (p, x, y, w) = example(23);
    let first = stamp(23);
    let make = |t| Input::new(&names, t, p, &x);
    let r = report(23, y);
    let a = make(first).unwrap();
    assert_eq!(make(Stamp { received: 48, ..first }).unwrap_err(), Error::FutureInput);
    assert_eq!(
        make(Stamp {
            issued: i64::MIN,
            ..first
        })
        .unwrap_err(),
        Error::FutureInput
    );
    assert_eq!(
        learn.observe(a, Outcome { received: 101, ..r }, w),
        Err(Error::FutureLabel)
    );
    assert_eq!(
        learn.observe(a, Outcome { received: 47, ..r }, w),
        Err(Error::InvalidOutcome)
    );
    assert_eq!(
        learn.observe(a, Outcome { series: 10, ..r }, w),
        Err(Error::InvalidOutcome)
    );
    assert_eq!(learn.observe(a, r, 0.), Err(Error::Weight));
    assert_eq!(learn.observations(), 0);
    learn.observe(a, r, w).unwrap();
    assert_eq!(learn.observe(a, r, w), Err(Error::KeyOrder));
    let b = make(Stamp { issued: 46, ..first }).unwrap();
    assert_eq!(
        learn.observe(b, Outcome { value: y + 1., ..r }, w),
        Err(Error::MixedOutcome)
    );
    learn.observe(b, r, w).unwrap();
    assert_eq!(learn.observations(), 2);
    let model = learn.fit().unwrap().0;
    assert_eq!(model.forecast(a).unwrap_err(), Error::NotReady);
    assert!(model.forecast(make(stamp(50)).unwrap()).is_ok());
    let reordered = Schema::new(&["contrast", "bias"]).unwrap();
    let invalid = Input::new(&reordered, stamp(56), p, &x).unwrap();
    assert_eq!(model.forecast(invalid).unwrap_err(), Error::Schema);
}
#[test]
fn rejects_malformed_models_and_values() {
    let (m, _) = trained();
    let original = m.to_bytes();
    for n in 0..original.len() {
        assert!(Model::from_bytes(&original[..n]).is_err())
    }
    let mut changed = original.clone();
    changed.extend([0]);
    assert!(Model::from_bytes(&changed).is_err());
    for v in [f64::NAN, f64::NEG_INFINITY, 1.2, 0.91] {
        let mut changed = original.clone();
        let start = changed.len() - 8;
        changed[start..].copy_from_slice(&v.to_le_bytes());
        assert!(Model::from_bytes(&changed).is_err());
        let values = [v * 2., 0.];
        assert_eq!(
            Input::new(m.schema(), stamp(1), Pilot::new(0., 1.).unwrap(), &values).unwrap_err(),
            Error::Predictors
        );
    }
    let mut changed = original;
    changed[8] = 3;
    assert_eq!(Model::from_bytes(&changed).unwrap_err(), Error::ClockMismatch);
    assert_eq!(Schema::new(&["x", "x"]).unwrap_err(), Error::Schema);
    assert_eq!(Pilot::new(0., 0.).unwrap_err(), Error::Pilot);
    assert_eq!(Pilot::new(f64::NAN, 0.1).unwrap_err(), Error::Pilot);
    assert_eq!(
        Trainer::new(schema(), 1, Clock::Receipts).fit().unwrap_err(),
        Error::NoExamples
    );
}
#[cfg(feature = "research")]
#[test]
fn a_proxy_record_never_enters_a_receipt_model() {
    let (m, _) = trained();
    let (p, x, _, _) = example(1);
    let proxy = Input::new(
        m.schema(),
        Stamp {
            clock: Clock::Nominal,
            ..stamp(500)
        },
        p,
        &x,
    )
    .unwrap();
    assert_eq!(m.forecast(proxy).unwrap_err(), Error::ClockMismatch);
    let mut learner = Trainer::new(schema(), 3000, Clock::Receipts);
    assert_eq!(learner.observe(proxy, report(500, 0.), 1.), Err(Error::ClockMismatch));
}
