//! The trainer of the shared network: hand-written derivatives, no look into the future, and a planted world to find.
#![cfg(feature = "train")]

use rust_weather_ml::{
    models::{
        apprentice::Memory,
        master::{plan, Master, Scales},
        numeric::{normal, Dice},
    },
    training::network::{grade, newborn, teach, Course, Diary, Shelf, SLOTS},
};

const INPUTS: usize = 4;

/// Rows and targets.
type Life = (Vec<f32>, Vec<f32>);

/// A station in a world with a rule for everybody, `tanh(x₀)`, and a habit of its own, `habit · x₁`.
fn station(dice: &mut Dice, days: usize, noise: f32) -> Life {
    let mut normal = || (0..12).map(|_| dice.unit()).sum::<f32>() - 6.0;
    let habit = normal();
    let rows: Vec<f32> = (0..days * SLOTS * INPUTS).map(|_| normal()).collect();
    let target = rows
        .chunks_exact(INPUTS)
        .map(|x| x[0].tanh() + habit * x[1] + noise * normal())
        .collect();
    (rows, target)
}

fn diary((rows, target): &Life, delay: usize) -> Diary<'_> {
    Diary {
        rows,
        target,
        delay,
        delayed_slots: 0,
    }
}

fn master(numbers: &[f32]) -> Master {
    let names = (0..INPUTS).map(|k| format!("x{k}")).collect();
    let scales = Scales {
        mean: vec![0.0; INPUTS],
        scale: vec![1.0; INPUTS],
        unit: 1.0,
    };
    Master::new(names, scales, numbers.to_vec())
}

/// Numbers far from the start, so that every part of the network matters.
fn grown(dice: &mut Dice) -> Vec<f32> {
    let mut numbers = newborn(INPUTS, 3);
    numbers.iter_mut().for_each(|n| *n += 0.1 * (dice.unit() - 0.5));
    numbers
}

#[test]
fn the_slopes_agree_with_small_steps_in_every_part_of_the_network() {
    let mut dice = Dice::new(1);
    let mut life = station(&mut dice, 30, 0.5);
    life.1.iter_mut().step_by(7).for_each(|t| *t = f32::NAN);
    let numbers = grown(&mut dice);
    for (delay, cut, mask) in [
        (3, 0, None),
        (2, 7, None),
        (3, 7, Some(42)),
        (4, 4, Some(81)),
        (4, 8, None),
    ] {
        let diary = Diary {
            delayed_slots: cut,
            ..diary(&life, delay)
        };
        let slope = grade(&numbers, &diary, 4, mask.map(Dice::new)).slope;
        for (part, range) in plan(INPUTS).into_iter().enumerate() {
            let way: Vec<f32> = range.clone().map(|_| dice.unit() - 0.5).collect();
            let score = |step: f32| {
                let mut moved = numbers.clone();
                moved[range.clone()]
                    .iter_mut()
                    .zip(&way)
                    .for_each(|(n, w)| *n += step * w);
                grade(&moved, &diary, 4, mask.map(Dice::new)).score
            };
            const STEP: f32 = 2e-3;
            let measured = (score(STEP) - score(-STEP)) / f64::from(2.0 * STEP);
            let written: f64 = slope[range.clone()]
                .iter()
                .zip(&way)
                .map(|(s, w)| f64::from(s * w))
                .sum();
            assert!(
                (measured - written).abs() < 0.01 * measured.abs() + 0.02,
                "part {part}, lag {delay}, first {cut} slots, mask {mask:?}: {written} but {measured}"
            );
        }
    }
}

#[test]
fn the_memory_becomes_available_at_the_first_permitted_slot() {
    let mut rng = Dice::new(91);
    let world = station(&mut rng, 9, 0.1);
    let nums = grown(&mut rng);
    // The first seven slots of the final day still need day 5. Slot
    // seven (23 UTC in phase 2) can also use day 6, exactly at delivery.
    let final_loss = |slot: usize, changed: usize, shift: f32| {
        let mut data = world.clone();
        for t in &mut data.1[changed * SLOTS..(changed + 1) * SLOTS] {
            *t += shift;
        }
        data.1[8 * SLOTS..].fill(f32::NAN);
        data.1[8 * SLOTS + slot] = 1.;
        let loss = |size: usize| {
            grade(
                &nums,
                &Diary {
                    delay: 2,
                    delayed_slots: 7,
                    rows: &data.0[..size * SLOTS * INPUTS],
                    target: &data.1[..size * SLOTS],
                },
                0,
                None,
            )
            .score
        };
        loss(9) - loss(8)
    };
    for s in 0..SLOTS {
        let d = |k| (final_loss(s, k, 3.) - final_loss(s, k, 0.)).abs();
        assert!(d(7) < 1e-10);
        if s < 7 {
            assert!(d(6) < 1e-10);
        } else {
            assert!(d(6) > 1e-5);
        }
        assert!(d(5) > 1e-5);
    }
}

#[test]
fn mixed_clock_matches_the_station_recall_for_each_hour() {
    let mut rng = Dice::new(4);
    let mut life = station(&mut rng, 21, 0.5);
    life.1.iter_mut().step_by(7).for_each(|t| *t = f32::NAN);
    let nums = grown(&mut rng);
    let network = master(&nums);
    // Build all complete daily memories once via the inference path.
    let mut memory = Memory::new(network.directions());
    let mut saved = vec![memory.recall()];
    let x = |i: usize| &life.0[i * INPUTS..(i + 1) * INPUTS];
    for (day, targets) in life.1.chunks_exact(SLOTS).enumerate() {
        memory.fade(network.keep());
        for (s, &t) in targets.iter().enumerate() {
            if t.is_finite() {
                network.look(x(day * SLOTS + s)).teach(&mut memory, f64::from(t), 1.);
            }
        }
        saved.push(memory.recall());
    }
    for lag in 2..=4 {
        for split in 0..=SLOTS {
            let mut expected = 0.;
            let mut count = 0;
            for (i, &t) in life.1.iter().enumerate() {
                if !t.is_finite() {
                    continue;
                }
                let past = (i / SLOTS + 1).saturating_sub(lag + usize::from(i % SLOTS < split));
                let (m, s) = network.look(x(i)).forecast(&saved[past]);
                let z = (f64::from(t) - m) / s;
                let (pdf, cdf) = normal(z);
                expected += s * (z * (2. * cdf - 1.) + 2. * pdf - 1. / std::f64::consts::PI.sqrt());
                count += 1;
            }
            let d = Diary {
                delayed_slots: split,
                ..diary(&life, lag)
            };
            let grade = grade(&nums, &d, 0, None);
            assert_eq!(grade.rows, count);
            assert!(
                (grade.score - expected).abs() < 1e-8,
                "lag {lag}, split {split}: {} vs {expected}",
                grade.score
            );
        }
    }
}

#[test]
fn uniform_delay_and_last_instant_agree_even_with_dropout() {
    let mut rng = Dice::new(5);
    let life = station(&mut rng, 30, 0.5);
    let nums = grown(&mut rng);
    let a = Diary {
        delayed_slots: SLOTS,
        ..diary(&life, 2)
    };
    let b = diary(&life, 3);
    let result = |d: &Diary| grade(&nums, d, 4, Some(Dice::new(11)));
    let x = result(&a);
    let y = result(&b);
    assert_eq!(x.score, y.score);
    assert_eq!(x.rows, y.rows);
    assert_eq!(x.slope, y.slope);
}

/// Continuous ranked probability score of a normal forecast, by definition: the integral of the squared distance between
/// the forecast curve and the step at the truth.
fn crps(mean: f64, spread: f64, truth: f64) -> f64 {
    const STEP: f64 = 0.002;
    let gap = |k: i32| {
        let x = -12.0 + STEP * f64::from(k);
        (normal(x).1 - f64::from(mean + spread * x >= truth)).powi(2)
    };
    (0..12_000).map(gap).sum::<f64>() * STEP * spread
}

#[test]
fn trains_on_the_same_forecasts_that_are_published() {
    let mut dice = Dice::new(2);
    let mut life = station(&mut dice, 25, 0.5);
    life.1.iter_mut().step_by(5).for_each(|t| *t = f32::NAN);
    let diary = diary(&life, 2);
    let numbers = grown(&mut dice);
    let network = master(&numbers);
    let day = |d: usize| {
        diary
            .rows
            .chunks_exact(INPUTS)
            .zip(diary.target)
            .skip(d * SLOTS)
            .take(SLOTS)
            .filter(|(_, t)| !t.is_nan())
    };
    let mut memory = Memory::new(network.directions());
    let mut published = 0.0;
    for d in 0..25 {
        memory.fade(network.keep());
        if d >= diary.delay {
            day(d - diary.delay).for_each(|(row, t)| network.look(row).teach(&mut memory, f64::from(*t), 1.0));
        }
        let station = memory.recall();
        for (row, target) in day(d) {
            let (mean, spread) = network.look(row).forecast(&station);
            published += crps(mean, spread, f64::from(*target));
        }
    }
    let trained = grade(&numbers, &diary, 0, None);
    assert_eq!(trained.rows, 160);
    assert!(
        (trained.score / published - 1.0).abs() < 1e-3,
        "{} but {published}",
        trained.score
    );
}

#[test]
fn finds_the_rule_of_the_world_and_the_habit_of_a_new_station() {
    let (mut dice, noise) = (Dice::new(4), 0.3);
    let lives: Vec<Life> = (0..24).map(|_| station(&mut dice, 60, noise)).collect();
    let diaries = lives.iter().map(|life| diary(life, 2)).collect();
    let course = Course {
        steps: 800,
        rate: 5e-3,
        seed: 1,
        threads: 4,
    };
    let numbers = teach(&[Shelf { diaries, read: 8 }], newborn(INPUTS, 1), &course);
    let score = |numbers: &[f32], new: &Life| {
        let grade = grade(numbers, &diary(new, 2), 30, None);
        grade.score / grade.rows as f64
    };
    let strangers: Vec<Life> = (0..10).map(|_| station(&mut dice, 60, noise)).collect();
    let mean = |numbers: &[f32]| strangers.iter().map(|s| score(numbers, s)).sum::<f64>() / 10.0;
    // Somebody who knows the rule and every habit, but not the noise, scores noise / √π.
    let perfect = f64::from(noise) / std::f64::consts::PI.sqrt();
    let (start, end) = (mean(&newborn(INPUTS, 1)), mean(&numbers));
    assert!(
        end < 1.15 * perfect,
        "{start} at the start, {end} at the end, {perfect} is perfect"
    );
}

#[test]
fn the_same_seed_gives_the_same_network_with_any_number_of_threads() {
    let mut dice = Dice::new(5);
    let lives: Vec<Life> = (0..5).map(|_| station(&mut dice, 12, 0.5)).collect();
    let shelf = [Shelf {
        diaries: lives
            .iter()
            .enumerate()
            .map(|(i, life)| Diary {
                delayed_slots: [0, 7, 8, 3, 7][i],
                ..diary(life, 2)
            })
            .collect(),
        read: 3,
    }];
    let train = |threads| {
        teach(
            &shelf,
            newborn(INPUTS, 1),
            &Course {
                steps: 4,
                rate: 1e-2,
                seed: 9,
                threads,
            },
        )
    };
    assert_eq!(train(1), train(3));
}
