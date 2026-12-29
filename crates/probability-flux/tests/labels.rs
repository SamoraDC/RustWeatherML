use probability_flux::{
    Clock, Error, Input, LabelChange::*, LabelTrainer, Outcome, Pilot, Schema, Stamp, Trainer, BUDGET, RIDGE,
};

fn stamp(group: i64, lead: i64) -> Stamp {
    Stamp {
        series: 1,
        issued: group - lead,
        valid: group,
        received: group - lead - 1,
        clock: Clock::Receipts,
    }
}
fn observed(t: i64, y: f64) -> Outcome {
    Outcome {
        series: 1,
        valid: t,
        received: t + 1,
        value: y,
    }
}
fn new(sc: &Schema, cap: usize, r: f64) -> LabelTrainer {
    LabelTrainer::new(sc.clone(), 500, Clock::Receipts, cap, r).unwrap()
}

#[test]
fn never_move_the_state_on_errors() {
    let sc = Schema::new(&["a"]).unwrap();
    for r in [-1., f64::NAN, f64::INFINITY] {
        assert!(matches!(
            LabelTrainer::new(sc.clone(), 500, Clock::Receipts, 1, r),
            Err(Error::InvalidRevision)
        ));
    }
    let case = |i, h| Input::new(&sc, stamp(i, h), Pilot::new(0., 1.).unwrap(), &[1.]).unwrap();
    let mut t = new(&sc, 1, 0.5);
    let mut control = new(&sc, 1, 0.5);
    t.observe(case(1, 1), observed(1, 0.), 1.).unwrap();
    let y = observed(1, 0.);
    for (i, h, obs, w, kind) in [
        (1, 1, y, 1., Error::KeyOrder),
        (1, 2, observed(1, 1.), 1., Error::MixedOutcome),
        (2, 1, observed(2, 1.), -1., Error::Weight),
        (3, 1, y, 1., Error::InvalidOutcome),
        (499, 1, observed(499, 2.), 1., Error::FutureLabel),
        (2, 1, observed(2, f64::NAN), 1., Error::InvalidOutcome),
    ] {
        assert_eq!(t.observe(case(i, h), obs, w).unwrap_err(), kind);
        assert_eq!(t.observations(), 1);
    }
    control.observe(case(1, 1), y, 1.).unwrap();
    for machine in [&mut t, &mut control] {
        machine.observe(case(1, 2), y, 2.).unwrap();
        machine.observe(case(2, 1), observed(2, 3.), 4.).unwrap();
    }
    let f = t.fit().unwrap();
    let reference = control.fit().unwrap();
    assert_eq!(f.groups(), 2);
    assert_eq!(f.original().model().to_bytes(), reference.original().model().to_bytes());
    assert_eq!(
        f.impact(1, Limited, 0.).unwrap().energy,
        reference.impact(1, Limited, 0.).unwrap().energy
    );
    assert_eq!(f.band(case(25, 2), 1, Limited, 0.).unwrap_err(), Error::NotReady);
    for (n, g) in [(2, 0.), (1, -0.1), (0, f64::NAN), (1, f64::INFINITY)] {
        assert_eq!(f.impact(n, Arbitrary, g).unwrap_err(), Error::InvalidRevision);
    }
    assert!(matches!(new(&sc, 0, 0.).fit(), Err(Error::NoExamples)));
}

#[test]
fn one_report_is_not_one_row() {
    let sc = Schema::new(&["a"]).unwrap();
    let pilot = Pilot::new(0., std::f64::consts::PI / 3_f64.sqrt()).unwrap();
    let mut coupled = new(&sc, 3, 0.5);
    let mut split = new(&sc, 3, 0.5);
    let mut corrected = Trainer::new(sc.clone(), 500, Clock::Receipts);
    for h in 1..=3 {
        let x = Input::new(&sc, stamp(6, h), pilot, &[1.]).unwrap();
        coupled.observe(x, observed(6, -100.), 1.).unwrap();
        corrected.observe(x, observed(6, 100.), 1.).unwrap();
        let artificial = Input::new(&sc, stamp(6 + h, h), pilot, &[1.]).unwrap();
        split.observe(artificial, observed(6 + h, -100.), 1.).unwrap();
    }
    let (other, report) = corrected.fit().unwrap();
    let joint = coupled.fit().unwrap();
    let wrong = split.fit().unwrap();
    assert_eq!(joint.groups(), 1);
    assert_eq!(wrong.groups(), 3);
    let budget = joint.impact(1, Arbitrary, report.gap).unwrap();
    let mistake = wrong.impact(1, Arbitrary, report.gap).unwrap();
    assert!((budget.ceiling / mistake.ceiling - 3.).abs() < 1e-10);
    assert_eq!(joint.impact(3, Arbitrary, report.gap).unwrap().energy, budget.energy);
    let x = Input::new(&sc, stamp(555, 1), pilot, &[1.]).unwrap();
    let old = joint.original().model().forecast(x).unwrap();
    let new = other.forecast(x).unwrap();
    for (i, (l, r)) in old.density_ratios().iter().zip(new.density_ratios()).enumerate() {
        let delta = if i < 10 { 2. * BUDGET } else { -2. * BUDGET };
        assert!((l - r - delta).abs() < 1e-8);
    }
    // On this contrast the CDF difference is 2B min(u,1-u). Evaluate
    // the quadratic energy including the ridge by hand on both half-axes.
    let actual = (2. * BUDGET).powi(2) * (pilot.scale() * (2. * 2_f64.ln() - 1.) + RIDGE);
    assert!(mistake.energy < actual && actual <= budget.energy);
    eprintln!(
        "counterexample, split {}, actual {}, grouped {}",
        mistake.energy, actual, budget.energy
    );
}

#[test]
fn finite_thresholds_zero_and_singular_features() {
    let s = Schema::new(&["a", "copy"]).unwrap();
    let p = Pilot::new(1., 2.).unwrap();
    let one = [1., 1.];
    let zero = [0., 0.];
    for (cap, radius, x) in [(7, 0., &one), (0, 20., &one), (4, 1., &zero)] {
        let mut t = new(&s, cap, radius);
        let mut plain = Trainer::new(s.clone(), 500, Clock::Receipts);
        for i in 0..3 {
            let y = observed(i, i as f64);
            let q = Input::new(&s, stamp(i, 1), p, x).unwrap();
            t.observe(q, y, 1.).unwrap();
            plain.observe(q, y, 1.).unwrap();
        }
        let f = t.fit().unwrap();
        let a = plain.fit_with_stability().unwrap();
        assert_eq!(a.model().to_bytes(), f.original().model().to_bytes());
        assert_eq!(f.impact(cap, Limited, 0.).unwrap().slope, 0.);
        assert_eq!(f.impact(cap, Limited, 0.).unwrap().ceiling, 0.);
        let q = Input::new(&s, stamp(550, 2), p, &[1., -1.]).unwrap();
        assert_eq!(a.band(q).unwrap().radii(), f.band(q, cap, Limited, 0.).unwrap().radii());
    }
}

#[test]
fn compare_with_refits_at_intermediate_and_extreme_corrections() {
    let s = Schema::new(&["a", "b", "c", "same"]).unwrap();
    let mut trained = new(&s, 24, 0.5);
    let x = |i: i64, h: i64| {
        let b = (i % 9) as f64 / 4. - 1.;
        [1., b, h as f64 - 2., b]
    };
    let pilot = |i: i64, h: i64| Pilot::new(12. + (i % 4) as f64 - h as f64, 0.5 + h as f64 / 3.).unwrap();
    let y = |i: i64| 11. + (i % 8) as f64 / 3.;
    let w = |i: i64, h: i64| if i % 9 == 0 { 0.002 } else { 3. * h as f64 };
    for i in 0..96 {
        for h in 1..=3 {
            trained
                .observe(
                    Input::new(&s, stamp(i, h), pilot(i, h), &x(i, h)).unwrap(),
                    observed(i, y(i)),
                    w(i, h),
                )
                .unwrap();
        }
    }
    let fit = trained.fit().unwrap();
    let mut checks = 0;
    for k in [1, 3, 24] {
        for amount in [-20_f64, -0.5, 0.27, 0.5, 30.] {
            let change = if amount.abs() <= 0.5 { Limited } else { Arbitrary };
            let mut t = Trainer::new(s.clone(), 500, Clock::Receipts);
            for i in 0..96 {
                let delta = if (i * 13 % 96) < k {
                    amount * if i % 2 == 0 { 1. } else { -1. }
                } else {
                    0.
                };
                for h in 1..=3 {
                    t.observe(
                        Input::new(&s, stamp(i, h), pilot(i, h), &x(i, h)).unwrap(),
                        observed(i, y(i) + delta),
                        w(i, h),
                    )
                    .unwrap();
                }
            }
            let (other, report) = t.fit().unwrap();
            for i in 0..24 {
                let h = i % 3 + 1;
                let test = if i == 0 { [1., 1., -1., -1.] } else { x(i, h) };
                let q = Input::new(&s, stamp(600 + i, h), pilot(i, h), &test).unwrap();
                let band = fit.band(q, k as usize, change, report.gap).unwrap();
                let moved = other.forecast(q).unwrap();
                for p in [0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999] {
                    let [lo, hi] = band.quantile(p).unwrap();
                    let value = moved.quantile(p).unwrap();
                    assert!(lo - 1e-9 <= value && value <= hi + 1e-9);
                    let [lo, hi] = band.cdf(value).unwrap();
                    assert!(lo - 1e-9 <= p && p <= hi + 1e-9);
                    checks += 2;
                }
            }
        }
    }
    assert_eq!(checks, 5040);
    eprintln!("15 stress refits and {checks} quantile or CDF checks");
}
