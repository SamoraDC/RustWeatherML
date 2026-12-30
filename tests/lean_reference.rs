//! Differential test, as AWS does for Cedar: random histories go through the Rust memory and through the exact
//! program that is proved correct in Lean (`formal/Formal/Exact.lean`), and both must agree.
//!
//! It needs Lean and the compiled proofs (`lake build` in `formal`), so it is ignored by default:
//! `cargo test --test lean_reference -- --ignored`

use rust_weather_ml::models::apprentice::Memory;
use std::{
    fmt::Write as _,
    io::Write as _,
    process::{Command, Stdio},
};

const CASES: usize = 300;

/// Small deterministic generator, so that failures can be repeated.
struct Dice(u64);

impl Dice {
    /// An integer from `low` to `high`.
    fn between(&mut self, low: i64, high: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (self.0 % (high - low + 1) as u64) as i64
    }
}

/// Fractions of 64 are exact in binary, so both programs receive the same numbers.
const PARTS: i64 = 64;

struct Hour {
    weight: i64,
    resid: i64,
    dir: Vec<i64>,
}

struct Case {
    size: usize,
    keep: i64,
    days: Vec<Vec<Hour>>,
}

fn random_case(dice: &mut Dice) -> Case {
    let size = dice.between(1, 5) as usize;
    let hour = |dice: &mut Dice| Hour {
        // One weight in five is zero: an hour without observation.
        weight: if dice.between(1, 5) == 1 {
            0
        } else {
            dice.between(1, 400)
        },
        resid: dice.between(-400, 400),
        dir: (0..size).map(|_| dice.between(-200, 200)).collect(),
    };
    let days = (0..dice.between(0, 6))
        .map(|_| (0..dice.between(0, 5)).map(|_| hour(dice)).collect())
        .collect();
    Case {
        size,
        keep: dice.between(0, PARTS),
        days,
    }
}

fn question(case: &Case) -> String {
    let mut text = format!("solve {} {}/{PARTS} {}", case.size, case.keep, case.days.len());
    for day in &case.days {
        write!(text, " {}", day.len()).unwrap();
        for hour in day {
            for x in [hour.weight, hour.resid].iter().chain(&hour.dir) {
                write!(text, " {x}/{PARTS}").unwrap();
            }
        }
    }
    text
}

fn ours(case: &Case) -> Vec<f64> {
    let part = |x: i64| x as f64 / PARTS as f64;
    let mut memory = Memory::new(case.size);
    for day in &case.days {
        memory.fade(part(case.keep));
        for hour in day {
            let dir: Vec<f32> = hour.dir.iter().map(|d| part(*d) as f32).collect();
            memory.learn(&dir, part(hour.weight), part(hour.resid));
        }
    }
    let recall = memory.recall();
    (0..case.size)
        .map(|k| {
            let unit: Vec<f32> = (0..case.size).map(|j| f32::from(j == k)).collect();
            recall.correct(&unit).0
        })
        .collect()
}

/// `a/b` with integers of any length.
fn fraction(text: &str) -> f64 {
    let (a, b) = text.split_once('/').unwrap();
    // Keep the leading digits of both numbers and count the ones dropped.
    let cut = |s: &str| {
        let digits = s.trim_start_matches('-');
        let kept = digits.len().min(18);
        (digits[..kept].parse::<f64>().unwrap(), (digits.len() - kept) as i32)
    };
    let ((x, dx), (y, dy)) = (cut(a), cut(b));
    let value = x / y * 10f64.powi(dx - dy);
    if a.starts_with('-') {
        -value
    } else {
        value
    }
}

/// The answers of the exact program, or what it says is wrong.
fn ask_lean(questions: &str) -> Result<String, String> {
    let mut lean = Command::new("lake")
        .args(["env", "lean", "--run", "Reference.lean"])
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/formal"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Lean is not installed");
    // This write fails only if the program has already stopped. Its messages then say why.
    let _ = lean.stdin.take().unwrap().write_all(questions.as_bytes());
    let output = lean.wait_with_output().unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    if output.status.success() {
        Ok(text)
    } else {
        Err(text + &String::from_utf8_lossy(&output.stderr))
    }
}

#[test]
#[ignore = "needs Lean"]
fn rust_and_lean_agree_on_random_histories() {
    let mut dice = Dice(20_261_225);
    let cases: Vec<Case> = (0..CASES).map(|_| random_case(&mut dice)).collect();
    let questions = cases.iter().map(question).collect::<Vec<_>>().join("\n");
    let text = ask_lean(&questions).expect("the exact program failed");
    let answers: Vec<&str> = text.lines().filter(|l| l.contains('/')).collect();
    assert_eq!(answers.len(), CASES, "one answer per history");
    let mut worst: f64 = 0.0;
    for (i, (case, answer)) in cases.iter().zip(answers).enumerate() {
        let values: Vec<_> = answer.split_whitespace().map(fraction).collect();
        let computed = ours(case);
        assert_eq!(computed.len(), case.size);
        assert_eq!(values.len(), computed.len(), "truncated Lean result in history {i}");
        for (rust, exact) in computed.iter().zip(values) {
            assert!(
                exact.is_finite() && rust.is_finite(),
                "nonfinite comparison in history {i}"
            );
            let gap = (rust - exact).abs() / exact.abs().max(1.0);
            assert!(gap < 1e-9, "history {i}: Rust {rust}, exact {exact}");
            worst = worst.max(gap);
        }
    }
    println!("{CASES} histories, largest relative difference {worst:.1e}");
}

/// The theorems need weights that are not negative, so any other history must be refused, not answered.
#[test]
#[ignore = "needs Lean"]
fn lean_refuses_a_negative_weight() {
    let message = ask_lean("solve 1 1/2 1 1 -1 1 1").unwrap_err();
    assert!(message.contains("negative weight"), "{message}");
}
