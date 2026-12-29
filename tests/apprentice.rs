//! The per-station memory. The expected numbers come from the exact program in `formal/Formal/Exact.lean`.

use rust_weather_ml::models::apprentice::Memory;

/// Small deterministic generator, so that failures can be repeated.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Between -1 and 1.
    fn signed(&mut self) -> f64 {
        2.0 * self.next() - 1.0
    }

    fn direction(&mut self, p: usize) -> Vec<f32> {
        (0..p).map(|_| self.signed() as f32).collect()
    }
}

#[test]
fn a_new_station_gets_no_correction_and_full_uncertainty() {
    let recall = Memory::new(3).recall();
    assert_eq!(recall.correct(&[1.0, 2.0, -2.0]), (0.0, 9.0));
}

#[test]
fn matches_the_exact_program() {
    let (a, b) = ([1.0, 0.5], [-1.0 / 3.0, 2.0]);
    let mut memory = Memory::new(2);
    let days: [&[(&[f32; 2], f64, f64)]; 3] = [
        &[(&a, 2.0, 0.3), (&b, 0.5, -0.7)],
        &[(&b, 0.5, -0.7)],
        &[(&a, 2.0, 0.3), (&a, 2.0, 0.3)],
    ];
    for day in days {
        memory.fade(0.99);
        for (dir, weight, resid) in day {
            memory.learn(*dir, *weight, *resid);
        }
    }
    let recall = memory.recall();
    // Exact.solve returns 56410302249/160245717410 and -16234927026/80122858705.
    assert!((recall.correct(&[1.0, 0.0]).0 - 56_410_302_249.0 / 160_245_717_410.0).abs() < 1e-7);
    assert!((recall.correct(&[0.0, 1.0]).0 + 16_234_927_026.0 / 80_122_858_705.0).abs() < 1e-7);
}

#[test]
fn one_more_hour_never_increases_the_uncertainty() {
    let (mut dice, p) = (Dice(7), 8);
    let mut memory = Memory::new(p);
    let weather: Vec<Vec<f32>> = (0..20).map(|_| dice.direction(p)).collect();
    let mut before: Vec<f64> = weather.iter().map(|w| memory.recall().correct(w).1).collect();
    for _ in 0..50 {
        let dir = dice.direction(p);
        memory.learn(&dir, dice.next(), dice.signed());
        let recall = memory.recall();
        for (w, old) in weather.iter().zip(&mut before) {
            let share = recall.correct(w).1;
            assert!(share >= 0.0 && share <= *old + 1e-12, "{share} after {old}");
            *old = share;
        }
    }
}

#[test]
fn two_years_of_hours_solve_to_rounding_error() {
    let (mut dice, p) = (Dice(99), 32);
    let truth: Vec<f64> = (0..p).map(|_| dice.signed()).collect();
    let mut memory = Memory::new(p);
    for _ in 0..730 {
        memory.fade(0.9955);
        for _ in 0..24 {
            let dir = dice.direction(p);
            let clean: f64 = dir.iter().zip(&truth).map(|(d, t)| f64::from(*d) * t).sum();
            memory.learn(&dir, 0.1, clean + 0.5 * dice.signed());
        }
    }
    let recall = memory.recall();
    assert!(memory.residual(&recall) < 1e-9, "{}", memory.residual(&recall));
    let error: f64 = (0..p)
        .map(|k| {
            let unit: Vec<f32> = (0..p).map(|j| f32::from(j == k)).collect();
            (recall.correct(&unit).0 - truth[k]).abs()
        })
        .fold(0.0, f64::max);
    assert!(error < 0.05, "worst coefficient off by {error}");
}

#[test]
fn survives_a_round_trip_through_json() {
    let mut memory = Memory::new(4);
    memory.learn(&[0.1, -0.2, 0.3, 0.7], 0.31, 1.7);
    let text = serde_json::to_string(&memory).unwrap();
    assert_eq!(serde_json::from_str::<Memory>(&text).unwrap(), memory);
}
