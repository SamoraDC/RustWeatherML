//! Error metrics shared by training, live verification and the README.

pub mod calendar;
pub mod panel;
pub mod thresholds;
pub mod uncertainty;
pub mod verification;

use serde::{Deserialize, Serialize};

/// Summary of `forecast − observed`, in °C.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub n: usize,
    pub mae: f64,
    pub rmse: f64,
    pub bias: f64,
    /// Share of forecasts within 2 °C of the truth (0–1).
    pub within_2c: f64,
}

/// Scores the given errors; `None` when there is nothing to score. NaN is skipped.
pub fn score(errors: impl IntoIterator<Item = f32>) -> Option<Score> {
    let (mut n, mut abs, mut square, mut sum, mut close) = (0usize, 0.0, 0.0, 0.0, 0usize);
    for e in errors.into_iter().filter(|e| e.is_finite()).map(f64::from) {
        n += 1;
        abs += e.abs();
        square += e * e;
        sum += e;
        close += usize::from(e.abs() <= 2.0);
    }
    let count = n as f64;
    (n > 0).then(|| Score {
        n,
        mae: abs / count,
        rmse: (square / count).sqrt(),
        bias: sum / count,
        within_2c: close as f64 / count,
    })
}

/// Quality of a series of chances (0–1) for something that happened or not.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Chance {
    pub n: usize,
    /// How often it happened.
    pub frequency: f64,
    /// Mean squared distance between the chance and what happened: 0 is perfect,
    /// and always answering `frequency` scores `frequency * (1 - frequency)`.
    pub brier: f64,
    /// Share of right answers when a chance of 50 % or more is read as "yes".
    pub right: f64,
}

/// Scores `(chance, happened)` pairs; pairs with a NaN are skipped.
pub fn chance(pairs: impl IntoIterator<Item = (f32, f32)>) -> Option<Chance> {
    let (mut n, mut happened, mut square, mut right) = (0usize, 0.0, 0.0, 0usize);
    for (p, y) in pairs
        .into_iter()
        .filter(|(p, y)| (0.0..=1.0).contains(p) && (*y == 0. || *y == 1.))
    {
        n += 1;
        happened += f64::from(y);
        square += f64::from(p - y).powi(2);
        right += usize::from((p >= 0.5) == (y >= 0.5));
    }
    if n == 0 {
        return None;
    }
    let count = n as f64;
    Some(Chance {
        n,
        frequency: happened / count,
        brier: square / count,
        right: right as f64 / count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_match_hand_computed_values() {
        let s = score([1.0, -3.0, f32::NAN, 2.0]).unwrap();
        assert_eq!((s.n, s.mae, s.bias), (3, 2.0, 0.0));
        assert!((s.rmse - (14.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!((s.within_2c - 2.0 / 3.0).abs() < 1e-12);
        assert!(score([f32::NAN]).is_none());
    }

    #[test]
    fn chances_are_scored_by_how_close_they_were_to_what_happened() {
        let s = chance([(0.8, 1.0), (0.5, 0.0), (0.1, 0.0), (f32::NAN, 1.0), (0.3, f32::NAN)]).unwrap();
        assert_eq!(s.n, 3);
        assert!((s.frequency - 1.0 / 3.0).abs() < 1e-6);
        assert!((s.brier - (0.04 + 0.25 + 0.01) / 3.0).abs() < 1e-6);
        assert!((s.right - 2.0 / 3.0).abs() < 1e-6, "50 % counts as a yes");
        assert!(chance([(f32::NAN, 1.0)]).is_none());
    }
}
