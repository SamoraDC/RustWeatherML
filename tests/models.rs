//! Tree ensembles: prediction, storage and (with `--features train`) fitting.

use rust_weather_ml::models::gbdt::{Forest, Node};

fn stump(feature: u16, threshold: f32, left: f32, right: f32, missing_goes_left: bool) -> Vec<Node> {
    let missing = if missing_goes_left { 1 } else { 2 };
    vec![
        Node::split(feature, threshold, 1, 2, missing),
        Node::leaf(left),
        Node::leaf(right),
    ]
}

#[test]
fn a_forest_adds_its_base_and_one_leaf_per_tree() {
    let f = Forest::new(
        10.0,
        vec![stump(0, 5.0, -1.0, 1.0, true), stump(1, 0.0, -0.25, 0.25, false)],
    );
    assert_eq!(f.predict(&[4.9, 3.0]), 9.25);
    assert_eq!(
        f.predict(&[5.0, -3.0]),
        10.75,
        "a value equal to the threshold goes right"
    );
    assert_eq!(
        f.predict(&[f32::NAN, f32::NAN]),
        9.25,
        "missing values follow the learned branch"
    );
    assert_eq!(Forest::constant(3.5).predict(&[]), 3.5);
}

#[test]
fn forests_survive_a_round_trip_through_json() {
    let edge = f32::from_bits(0.3_f32.to_bits() + 1); // one digit lost in the text would move it to the other side
    let f = Forest::new(0.1, vec![stump(2, edge, 1.0 / 3.0, -2.0e-7, true)]);
    let back: Forest = serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
    for x in [0.3, edge, 0.4, f32::NAN] {
        assert_eq!(
            f.predict(&[0.0, 0.0, x]).to_bits(),
            back.predict(&[0.0, 0.0, x]).to_bits()
        );
    }
}

#[cfg(feature = "train")]
mod fitting {
    use rust_weather_ml::models::gbdt::{fit, Columns, Loss, Params};

    /// Two informative features, one constant, and missing values that carry signal.
    fn data(n: usize) -> (Columns, Vec<f64>) {
        let mut x = Columns::with_capacity(n, 3);
        let mut y = Vec::new();
        for i in 0..n {
            let a = ((i * 7919) % 1000) as f32 / 1000.0;
            let b = if i % 5 == 0 {
                f32::NAN
            } else {
                ((i * 104_729) % 1000) as f32 / 1000.0
            };
            x.push(&[a, b, 1.0]);
            y.push((if a < 0.5 { 0.0 } else { 3.0 }) + if b.is_nan() { 2.0 } else { f64::from(b) });
        }
        (x, y)
    }

    #[test]
    fn learns_a_step_a_slope_and_the_meaning_of_missing() {
        let (x, y) = data(4000);
        let forest = fit(
            &x,
            &y,
            &Params {
                trees: 200,
                leaves: 15,
                min_leaf: 20.0,
                ..Params::default()
            },
            Loss::Squared,
        );
        for (row, want) in [
            ([0.2, 0.5, 1.0], 0.5),
            ([0.8, 0.5, 1.0], 3.5),
            ([0.8, f32::NAN, 1.0], 5.0),
        ] {
            let got = forest.predict(&row);
            assert!((got - want).abs() < 0.12, "{row:?}: got {got}, want {want}");
        }
    }

    #[test]
    fn raw_prediction_matches_the_binned_training_path() {
        let (x, y) = data(3000);
        let (forest, reference) =
            rust_weather_ml::models::gbdt::fit_with_reference(&x, &y, &Params::default(), Loss::Squared);
        let worst = (0..x.rows())
            .map(|i| (f64::from(forest.predict(&x.row(i))) - reference[i]).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-4, "largest difference {worst}");
    }

    #[test]
    fn logistic_loss_returns_log_odds() {
        let n = 4000;
        let mut x = Columns::with_capacity(n, 1);
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(i % 10 < if i % 2 == 0 { 8 } else { 1 })))
            .collect();
        (0..n).for_each(|i| x.push(&[(i % 2) as f32]));
        let forest = fit(
            &x,
            &y,
            &Params {
                trees: 100,
                columns: 1.0,
                min_leaf: 10.0,
                ..Params::default()
            },
            Loss::Logistic,
        );
        let p = |v: f32| 1.0 / (1.0 + (-forest.predict(&[v])).exp());
        assert!(
            (p(0.0) - 0.8).abs() < 0.03 && (p(1.0) - 0.0).abs() < 0.05,
            "{} {}",
            p(0.0),
            p(1.0)
        );
    }
}

#[test]
fn corrupted_forests_are_rejected_before_prediction() {
    let tree = Forest::new(0., vec![stump(2, 1., 2., 3., true)]);
    assert!(tree.validate(3).is_ok());
    assert!(tree.validate(2).is_err());
    let packed = serde_json::to_value(tree).unwrap();
    for (name, bad) in [
        ("sizes", vec![0, 3]),
        ("sizes", vec![4]),
        ("left", vec![0, 0, 0]),
        ("right", vec![1, 0, 0]),
        ("right", vec![3, 0, 0]),
        ("missing", vec![0, 0, 0]),
        ("feature", vec![-2, -1, -1]),
        ("feature", vec![-1, -1, -1]),
        ("feature", vec![65535, -1, -1]),
        ("value", vec![1, 2]),
    ] {
        let mut corrupted = packed.clone();
        corrupted[name] = serde_json::json!(bad);
        assert!(serde_json::from_value::<Forest>(corrupted).is_err(), "column {name}");
    }
}
