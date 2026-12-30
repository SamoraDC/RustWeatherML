//! Teaches the shared network from zero: no library, every derivative written by hand.
//!
//! One lesson is the life of a station, day after day as in production: it is forecast with what it knew, then it
//! learns. The score of the forecasts is differentiated through that whole life, so the network learns which directions
//! make stations easy to tell apart, and not only which correction is right on average.
//!
//! The memory of day `D` is `S = keep · S₋₁ + Σ w φφ'`, `b = keep · b₋₁ + Σ w r φ` and its answer solves
//! `(1 + S) d = b`. The derivative of a solution needs no more than another solution of the same system
//! (`formal/Formal/Slopes.lean`), which is why no step of the elimination has to be differentiated.

use super::parallel;
use crate::models::{
    linear::dot,
    master::{mix, plan, silu, DEEP, DIRECTIONS as P, FLOOR, SHIFT, SKIP, WIDTH},
    numeric::{exp, normal, sigmoid, softplus, Dice},
};
use std::{
    array::from_fn,
    collections::VecDeque,
    f64::consts::PI,
    ops::{Add, Mul, Range},
};

/// Rows of one day: neighbouring hours say almost the same, so one in three is read.
pub const SLOTS: usize = 8;
/// Hidden units switched off at each row, out of 256.
const DROPPED: u8 = 26;
/// Steeper slopes are shortened to this length.
const LONGEST: f64 = 1.0;
/// Steps until the full learning rate.
const WARM_UP: usize = 50;
const DECAY: f32 = 1e-2;
/// A newborn memory loses half of its weight in 270 days: `ln(ln 2 / 270)`.
const HALF_LIFE: f32 = -5.964935;
/// One observation is worth 0.3 at first: `ln 0.3`.
const WORTH: f32 = -1.203973;

/// The life of one station, for one age of the forecast.
#[derive(Debug, Clone, Copy)]
pub struct Diary<'a> {
    /// Inputs in standard deviations, `[day][slot][input]`.
    pub rows: &'a [f32],
    /// What the network has to say, in its own units, `[day][slot]`. NaN where the station was silent.
    pub target: &'a [f32],
    /// Days until a day is known when a forecast is issued.
    pub delay: usize,
    /// The first hours of a nominal issue day may precede the final
    /// observation from the previous day. Use one older state there.
    pub delayed_slots: usize,
}

/// Diaries of one kind, and how many of them each step reads.
pub struct Shelf<'a> {
    pub diaries: Vec<Diary<'a>>,
    pub read: usize,
}

pub struct Course {
    pub steps: usize,
    /// Learning rate after the warm-up. It falls to zero along half a cosine.
    pub rate: f32,
    pub seed: u64,
    pub threads: usize,
}

/// The outcome of one lesson, summed over its rows.
#[derive(Debug, Clone)]
pub struct Grade {
    /// Continuous ranked probability score.
    pub score: f64,
    pub rows: usize,
    /// Derivative of the score by each number of the network.
    pub slope: Vec<f32>,
}

type Vector = [f64; P];
/// A symmetric matrix.
type Square = [Vector; P];

/// An observed hour: what the network and the station said about it, and what the way back needs to know.
struct Row {
    slot: usize,
    first: [f32; WIDTH],
    first_mask: [f32; WIDTH],
    first_slope: [f32; WIDTH],
    second: [f32; WIDTH],
    second_mask: [f32; WIDTH],
    second_slope: [f32; WIDTH],
    base: f64,
    spread: f64,
    spread_slope: f64,
    direction: Vector,
    error: f64,
    weight: f64,
    /// `(1 + S)⁻¹ · direction`, with the memory that forecast this hour.
    solved: Vector,
    mean: f64,
    width: f64,
}

/// The memory that forecast a day.
struct Day {
    /// Its observed hours, as positions in the list of rows.
    rows: Range<usize>,
    s: Square,
    b: Vector,
    coef: Vector,
}

/// `y += a · x`
#[inline(always)]
fn add<const N: usize, T: Copy + Add<Output = T> + Mul<Output = T>>(y: &mut [T; N], a: T, x: &[T; N]) {
    for k in 0..N {
        y[k] = y[k] + a * x[k];
    }
}

/// `s += a · x y'`
#[inline(always)]
fn add_outer(s: &mut Square, a: f64, x: &Vector, y: &Vector) {
    for i in 0..P {
        add(&mut s[i], a * x[i], y);
    }
}

#[inline(always)]
fn fade(s: &mut Square, b: &mut Vector, keep: f64) {
    for row in s.iter_mut().chain([b]) {
        for v in row {
            *v *= keep;
        }
    }
}

/// Upper factor `U` of `1 + s = U'U`.
#[inline(always)]
fn factor(s: &Square) -> Square {
    let mut u = *s;
    for k in 0..P {
        u[k][k] += 1.0;
    }
    for k in 0..P {
        let root = u[k][k].sqrt();
        for j in k..P {
            u[k][j] /= root;
        }
        let row = u[k];
        for i in k + 1..P {
            for j in i..P {
                u[i][j] -= row[i] * row[j];
            }
        }
    }
    u
}

/// Solves `U'U x = v` for several right-hand sides at once.
#[inline(always)]
fn solve<const N: usize>(u: &Square, mut v: [[f64; N]; P]) -> [[f64; N]; P] {
    for k in 0..P {
        let mut x = v[k];
        x.iter_mut().for_each(|x| *x /= u[k][k]);
        for j in k + 1..P {
            add(&mut v[j], -u[k][j], &x);
        }
        v[k] = x;
    }
    for k in (0..P).rev() {
        let mut x = v[k];
        for j in k + 1..P {
            add(&mut x, -u[k][j], &v[j]);
        }
        x.iter_mut().for_each(|x| *x /= u[k][k]);
        v[k] = x;
    }
    v
}

#[inline(always)]
fn silu_slope(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline(always)]
fn each(f: impl Fn(usize) -> f32) -> [f32; WIDTH] {
    let mut out = [0.0; WIDTH];
    for k in 0..WIDTH {
        out[k] = f(k);
    }
    out
}

/// Hidden units that are switched on, scaled so that the sum stays the same on average.
#[inline(always)]
fn mask(dice: &mut Option<Dice>) -> [f32; WIDTH] {
    let Some(dice) = dice else { return [1.0; WIDTH] };
    let mut bytes = [0; WIDTH];
    bytes
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .for_each(|chunk| *chunk = dice.roll().to_le_bytes());
    each(|k| {
        if bytes[k] < DROPPED {
            0.0
        } else {
            256.0 / (256.0 - f32::from(DROPPED))
        }
    })
}

/// The life of the station from day `first` on, as [`crate::models::workshop`] would live it.
#[inline(always)]
fn live(numbers: &[f32], diary: &Diary, first: usize, mut dice: Option<Dice>) -> (Vec<Day>, Vec<Row>) {
    let inputs = diary.rows.len() / diary.target.len();
    let [w1, a1, w2, a2, out, out_at, skip, skip_at, slow, worth] = plan(inputs).map(|part| &numbers[part]);
    let (keep, worth) = (f64::from(exp(-exp(slow[0]))), f64::from(exp(worth[0])));
    let mut rows: Vec<Row> = Vec::with_capacity(diary.target.len());
    let mut days: Vec<Day> = Vec::with_capacity(diary.target.len() / SLOTS);
    let (mut s, mut b) = ([[0.0; P]; P], [0.0; P]);
    let table = diary
        .rows
        .chunks_exact(inputs * SLOTS)
        .zip(diary.target.as_chunks::<SLOTS>().0);
    for (d, (hours, target)) in table.enumerate() {
        fade(&mut s, &mut b, keep);
        if let Some(known) = d.checked_sub(diary.delay) {
            for row in &rows[days[known].rows.clone()] {
                add_outer(&mut s, row.weight, &row.direction, &row.direction);
                add(&mut b, row.weight * row.error, &row.direction);
            }
        }

        let from = rows.len();
        for (slot, x) in hours.chunks_exact(inputs).enumerate() {
            if d < first || target[slot].is_nan() {
                continue;
            }
            let bent = mix::<WIDTH>(x, w1, a1);
            let plain = each(|k| silu(bent[k]));
            let first_mask = mask(&mut dice);
            let seen = each(|k| plain[k] * first_mask[k]);
            let deeper = mix::<WIDTH>(&seen, w2, a2);
            let second_mask = mask(&mut dice);
            let second = each(|k| (plain[k] + silu(deeper[k])) * second_mask[k]);
            let deep = mix::<DEEP>(&second, out, out_at);
            let line = mix::<SKIP>(x, skip, skip_at);
            let base = f64::from(deep[0] + line[0]);
            let spread = f64::from(softplus(deep[1] + SHIFT) + FLOOR);
            rows.push(Row {
                slot,
                first: seen,
                first_mask,
                first_slope: each(|k| silu_slope(bent[k])),
                second,
                second_mask,
                second_slope: each(|k| silu_slope(deeper[k])),
                base,
                spread,
                spread_slope: f64::from(sigmoid(deep[1] + SHIFT)),
                direction: from_fn(|k| f64::from(deep[2 + k] + line[1 + k])),
                error: f64::from(target[slot]) - base,
                weight: worth / (spread * spread),
                solved: [0.0; P],
                mean: 0.0,
                width: 0.0,
            });
        }

        let mut day = Day {
            rows: from..rows.len(),
            s,
            b,
            coef: [0.0; P],
        };
        if !day.rows.is_empty() {
            let u = factor(&s);
            let mut sides = [[0.0; SLOTS]; P];
            for (h, row) in rows[from..].iter().enumerate() {
                for k in 0..P {
                    sides[k][h] = row.direction[k];
                }
            }
            let sides = solve(&u, sides);
            day.coef = solve(&u, b.map(|v| [v])).map(|[v]| v);
            for (h, row) in rows[from..].iter_mut().enumerate() {
                row.solved = from_fn(|k| sides[k][h]);
                row.mean = row.base + dot(&row.direction, &day.coef);
                row.width = (row.spread * row.spread + dot(&row.direction, &row.solved)).sqrt();
            }
        }
        days.push(day);
    }
    (days, rows)
}

/// Adds `x · y` to the slopes of a layer that turned `x` into something with slope `y`.
#[inline(always)]
fn push<const N: usize>(x: &[f32], y: &[f32; N], weights: &mut [f32], offsets: &mut [f32]) {
    for (x, w) in x.iter().zip(weights.as_chunks_mut::<N>().0) {
        add(w, *x, y);
    }
    offsets.iter_mut().zip(y).for_each(|(o, y)| *o += y);
}

#[inline(always)]
fn study(numbers: &[f32], diary: &Diary, first: usize, dice: Option<Dice>, score_slots: Range<usize>) -> Grade {
    let inputs = diary.rows.len() / diary.target.len();
    let [_, _, w2, _, out, _, _, _, slow, _] = plan(inputs).map(|part| &numbers[part]);
    let (w2, out) = (w2.as_chunks::<WIDTH>().0, out.as_chunks::<DEEP>().0);
    let slow = exp(slow[0]);
    let keep = f64::from(exp(-slow));
    let mut slope = vec![0.0f32; numbers.len()];
    let [d_w1, d_a1, d_w2, d_a2, d_out, d_out_at, d_skip, d_skip_at, d_slow, d_worth] = slope
        .get_disjoint_mut(plan(inputs))
        .expect("the parts of the plan do not overlap");
    let (mut score, mut by_keep, mut by_worth) = (0.0, 0.0, 0.0);

    let (days, rows) = live(numbers, diary, first, dice);
    let mut scored = 0;
    // Slope of the score by the memory of a day, for the day at hand and for the `delay` days after it.
    let (mut by_s, mut by_b) = ([[0.0; P]; P], [0.0; P]);
    let mut asked: VecDeque<(Square, Vector)> = VecDeque::with_capacity(diary.delay + 2);
    for (d, day) in days.iter().enumerate().rev() {
        // What the forecasts of this day ask of the memory, on top of what later days ask of it.
        fade(&mut by_s, &mut by_b, keep);
        let mut ask = [0.0; P];
        let mut slopes = [[0.0; 3]; SLOTS];
        for (row, slopes) in rows[day.rows.clone()].iter().zip(&mut slopes) {
            // Only suppress the direct loss. All rows still contribute to
            // the forward memory and the indirect derivative below.
            if !score_slots.contains(&row.slot) {
                continue;
            }
            scored += 1;
            let z = (row.base + row.error - row.mean) / row.width;
            let (density, below) = normal(z);
            let by_width = 2.0 * density - 1.0 / PI.sqrt();
            score += row.width * (z * (2.0 * below - 1.0) + by_width);
            // How the score answers to the mean, the spread and the doubt about the station.
            *slopes = [
                1.0 - 2.0 * below,
                by_width * row.spread / row.width,
                by_width / (2.0 * row.width),
            ];
            add(&mut ask, slopes[0], &row.solved);
            add_outer(&mut by_s, -slopes[2], &row.solved, &row.solved);
        }
        add(&mut by_b, 1.0, &ask);
        add_outer(&mut by_s, -0.5, &ask, &day.coef);
        add_outer(&mut by_s, -0.5, &day.coef, &ask);
        if let Some(before) = d.checked_sub(1).map(|d| &days[d]) {
            by_keep += dot(by_s.as_flattened(), before.s.as_flattened()) + dot(&by_b, &before.b);
        }
        asked.push_front((by_s, by_b));
        asked.truncate(diary.delay + 1);

        for (row, slopes) in rows[day.rows.clone()].iter().zip(&slopes) {
            let &[mut by_mean, mut by_spread, by_doubt] = slopes;
            let mut by_direction: Vector = from_fn(|k| by_mean * day.coef[k] + 2.0 * by_doubt * row.solved[k]);
            // The row was forecast today and taught the memory `delay` days later.
            if let Some((s, b)) = asked.get(diary.delay) {
                let mut turned = [0.0; P];
                for k in 0..P {
                    add(&mut turned, row.direction[k], &s[k]);
                }
                let pushed = row.weight * dot(b, &row.direction);
                let by_weight = row.weight * dot(&turned, &row.direction) + row.error * pushed;
                add(&mut by_direction, 2.0 * row.weight, &turned);
                add(&mut by_direction, row.weight * row.error, b);
                by_mean -= pushed;
                by_spread -= 2.0 * by_weight / row.spread;
                by_worth += by_weight;
            }

            let mut line = [by_mean as f32; SKIP];
            let mut deep = [by_mean as f32; DEEP];
            deep[1] = (by_spread * row.spread_slope) as f32;
            for k in 0..P {
                line[1 + k] = by_direction[k] as f32;
                deep[2 + k] = by_direction[k] as f32;
            }
            let x = &diary.rows[(d * SLOTS + row.slot) * inputs..][..inputs];
            let last = each(|k| dot(&out[k], &deep) * row.second_mask[k]);
            let second = each(|k| last[k] * row.second_slope[k]);
            let first = each(|k| (last[k] + dot(&w2[k], &second) * row.first_mask[k]) * row.first_slope[k]);
            push(x, &line, d_skip, d_skip_at);
            push(&row.second, &deep, d_out, d_out_at);
            push(&row.first, &second, d_w2, d_a2);
            push(x, &first, d_w1, d_a1);
        }
    }
    d_slow[0] = -(by_keep * keep) as f32 * slow;
    d_worth[0] = by_worth as f32;
    Grade {
        score,
        rows: scored,
        slope,
    }
}

/// Extra lag shifts the complete sequence of states by one day. A row
/// teaches with its pre-memory error, independent of which state was used
/// to predict it. The two runs share every dropout mask. Their disjoint
/// losses therefore have exactly the sum of the two gradients.
#[inline(always)]
fn timed(numbers: &[f32], diary: &Diary, first: usize, dice: Option<Dice>) -> Grade {
    let boundary = diary.delayed_slots;
    assert!(boundary <= SLOTS && diary.delay > 0, "invalid memory schedule");
    if boundary == 0 {
        return study(numbers, diary, first, dice, 0..SLOTS);
    }
    let older = Diary {
        delay: diary.delay + 1,
        delayed_slots: 0,
        ..*diary
    };
    if boundary == SLOTS {
        return study(numbers, &older, first, dice, 0..SLOTS);
    }
    let mut early = study(numbers, &older, first, dice.clone(), 0..boundary);
    let late = study(numbers, diary, first, dice, boundary..SLOTS);
    early.score += late.score;
    early.rows += late.rows;
    for (a, b) in early.slope.iter_mut().zip(late.slope) {
        *a += b;
    }
    early
}

/// Scores the forecasts of a diary from day `first` on, with the slope by every number of the network. With `dice`,
/// some hidden units are switched off at random, which keeps the network from leaning on any of them.
pub fn grade(numbers: &[f32], diary: &Diary, first: usize, dice: Option<Dice>) -> Grade {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(numbers: &[f32], diary: &Diary, first: usize, dice: Option<Dice>) -> Grade {
            timed(numbers, diary, first, dice)
        }
        // SAFETY: the processor has these instructions. They do the same operations, several at a time.
        return unsafe { wide(numbers, diary, first, dice) };
    }
    timed(numbers, diary, first, dice)
}

/// A network that has learned nothing: small random numbers and no correction.
pub fn newborn(inputs: usize, seed: u64) -> Vec<f32> {
    let mut dice = Dice::new(seed);
    let mut numbers = Vec::with_capacity(plan(inputs)[9].end);
    let sizes = [inputs, inputs, WIDTH, WIDTH].map(|n| 1.0 / (n as f32).sqrt());
    let sizes = [
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        0.1 * sizes[3],
        0.0,
        0.1 * sizes[0],
        0.0,
        0.0,
        0.0,
    ];
    for (part, size) in plan(inputs).into_iter().zip(sizes) {
        numbers.extend(part.map(|_| size * (2.0 * dice.unit() - 1.0)));
    }
    let [.., skip, skip_at, slow, worth] = plan(inputs);
    // The linear path starts with directions only, and the first direction is the same for every weather: with it a
    // station can learn a constant error from the first day.
    numbers[skip].iter_mut().step_by(SKIP).for_each(|n| *n = 0.0);
    numbers[skip_at.start + 1] = 0.2;
    numbers[slow.start] = HALF_LIFE;
    numbers[worth.start] = WORTH;
    numbers
}

/// Teaches `numbers` and gives the average of the networks along the way, which is steadier than the last one.
pub fn teach(shelves: &[Shelf], mut numbers: Vec<f32>, course: &Course) -> Vec<f32> {
    let mut dice = Dice::new(course.seed);
    let mut average = numbers.clone();
    let (mut speed, mut size) = (vec![0.0f32; numbers.len()], vec![0.0f32; numbers.len()]);
    let (mut speed_left, mut size_left) = (1.0, 1.0);
    let started = std::time::Instant::now();
    for step in 0..course.steps {
        if course.steps >= 500 && (step == 10 || (step > 0 && step % 100 == 0)) {
            eprintln!(
                "seed {}: step {}/{} in {:.1}s",
                course.seed,
                step,
                course.steps,
                started.elapsed().as_secs_f64()
            );
        }
        let mut lessons = Vec::new();
        for shelf in shelves {
            for _ in 0..shelf.read {
                let diary = &shelf.diaries[dice.below(shelf.diaries.len())];
                // Half of the lessons start later, with a station that nobody knows yet.
                let late = diary.target.len() / SLOTS * 4 / 5;
                let first = if dice.below(2) == 0 { 0 } else { dice.below(late.max(1)) };
                lessons.push((diary, first, Dice::new(dice.roll())));
            }
        }
        let grades = parallel(&lessons, course.threads, |(diary, first, dice)| {
            grade(&numbers, diary, *first, Some(dice.clone()))
        });
        let rows = grades.iter().map(|g| g.rows).sum::<usize>().max(1) as f32;
        let mut slope = vec![0.0f32; numbers.len()];
        for grade in &grades {
            slope.iter_mut().zip(&grade.slope).for_each(|(sum, s)| *sum += s / rows);
        }
        let length = slope.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>().sqrt();
        let shorten = (LONGEST / (length + 1e-6)).min(1.0) as f32;

        // Adam, with the decay of the weights apart from the slopes.
        let done = step as f32 / course.steps as f32;
        let warm = ((step + 1) as f32 / WARM_UP as f32).min(1.0);
        let rate = course.rate * warm * (1.0 - done * done * (3.0 - 2.0 * done));
        speed_left *= 0.9;
        size_left *= 0.999;
        let decayed = numbers.len() - 2;
        for (k, s) in slope.iter().map(|s| s * shorten).enumerate() {
            if k < decayed {
                numbers[k] *= 1.0 - rate * DECAY;
            }
            speed[k] = 0.9 * speed[k] + 0.1 * s;
            size[k] = 0.999 * size[k] + 0.001 * s * s;
            let (speed, size) = (speed[k] / (1.0 - speed_left), size[k] / (1.0 - size_left));
            numbers[k] -= rate * speed / (size.sqrt() + 1e-8);
        }
        let old = ((1 + step) as f32 / (10 + step) as f32).min(0.995);
        average
            .iter_mut()
            .zip(&numbers)
            .for_each(|(a, n)| *a += (1.0 - old) * (n - *a));
    }
    average
}
