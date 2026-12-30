//! Sensitivity to a change in the frequency of whole recorded weeks.
//!
//! Positive scores favor the challenger. Move at most epsilon of a uniform
//! calendar, preserving all cities and forecast leads within each week.
//! This is a deterministic finite-support stress test, not a confidence bound.
use anyhow::{ensure, Result};
use serde::Serialize;
const TOL: f64 = 1e-10;

#[derive(Clone, Debug, Serialize)]
pub struct Witness {
    pub radius: f64,
    pub moved: f64,
    pub weights: Vec<f64>,
    pub score: f64,
    pub cut: f64,
    pub lower_bound: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Stress {
    pub weekly: Vec<f64>,
    pub average: f64,
    /// Smallest radius with nonpositive minimum score. None if even the worst week wins.
    pub break_even: Option<f64>,
    /// A near-zero component may affect the qualitative verdict due to rounding.
    pub unresolved: bool,
    pub results: Vec<Witness>,
}

struct Ranking<'a> {
    g: &'a [f64],
    order: Vec<usize>,
    base: f64,
    average: f64,
}
impl<'a> Ranking<'a> {
    fn new(g: &'a [f64]) -> Result<Self> {
        ensure!(
            g.len() >= 2 && g.iter().all(|x| x.is_finite()),
            "need at least two finite weeks"
        );
        let base = 1. / g.len() as f64;
        let average = g.iter().map(|x| x * base).sum::<f64>();
        let mut order: Vec<_> = (0..g.len()).collect();
        order.sort_by(|&a, &b| g[b].total_cmp(&g[a]));
        ensure!(
            average.is_finite() && (g[order[0]] - g[order[g.len() - 1]]).is_finite(),
            "loss overflow"
        );
        Ok(Self {
            g,
            order,
            base,
            average,
        })
    }
    fn worst(&self) -> usize {
        self.order[self.g.len() - 1]
    }
    fn break_even(&self) -> Option<f64> {
        if self.average <= 0. {
            return Some(0.);
        }
        let floor = self.g[self.worst()];
        if floor > 0. {
            return None;
        }
        if floor == 0. {
            return Some(self.base * self.g.iter().filter(|&&v| v > 0.).count() as f64);
        }
        let mut value = self.average;
        for (i, &j) in self.order.iter().enumerate() {
            let slope = self.g[j] - floor;
            if slope > 0. && value <= self.base * slope {
                return Some((i as f64 * self.base + value / slope).clamp(0., 1.));
            }
            value -= self.base * slope;
        }
        // Extremely small negative minimum, with cancellation in summation.
        Some(self.base * self.g.iter().filter(|&&v| v > floor).count() as f64)
    }
    fn minimize(&self, r: f64) -> Result<Witness> {
        ensure!((0.0..=1.).contains(&r), "invalid variation radius");
        let w = self.worst();
        let m = self.g[w];
        let mut q = vec![self.base; self.g.len()];
        let mut left = r;
        let mut cut = m;
        for &i in &self.order {
            if self.g[i] <= m {
                break;
            }
            if left <= 0. {
                cut = self.g[i];
                break;
            }
            let amount = self.base.min(left);
            q[i] -= amount;
            q[w] += amount;
            left -= amount;
            if amount < self.base {
                cut = self.g[i];
                break;
            }
        }
        let sum = q.iter().sum::<f64>();
        let moved = q.iter().map(|p| (self.base - p).max(0.)).sum::<f64>();
        let tv = q.iter().map(|p| (self.base - p).abs()).sum::<f64>() * 0.5;
        let score = q.iter().zip(self.g).map(|(p, x)| p * x).sum::<f64>();
        let lower_bound = self.g.iter().map(|&x| x.min(cut) * self.base).sum::<f64>() - (cut - m) * r;
        ensure!(
            (sum - 1.).abs() < TOL
                && q.iter().all(|p| (0.0..=1.0 + TOL).contains(p))
                && moved <= r + TOL
                && (moved - tv).abs() < TOL,
            "infeasible calendar"
        );
        ensure!((score - lower_bound).abs() < TOL, "primal/dual check failed");
        Ok(Witness {
            radius: r,
            moved,
            weights: q,
            score,
            cut,
            lower_bound,
        })
    }
}

/// Report the entire registered family rather than selecting the most favorable radius.
pub fn assess(weekly: &[f64]) -> Result<Stress> {
    let ranking = Ranking::new(weekly)?;
    let break_even = ranking.break_even();
    if let Some(r) = break_even {
        let margin = ranking.minimize(r)?.score;
        ensure!(
            if r == 0. { margin <= TOL } else { margin.abs() < TOL },
            "invalid critical radius"
        );
    }
    let results = [0., ranking.base, 2. * ranking.base, 0.1, 0.25, 1.]
        .into_iter()
        .map(|r| ranking.minimize(r))
        .collect::<Result<Vec<_>>>()?;
    let unresolved = ranking.average.abs() < TOL
        || weekly.iter().any(|x| x.abs() < TOL)
        || results.iter().any(|w| w.score.abs() < TOL);
    Ok(Stress {
        weekly: weekly.to_vec(),
        average: ranking.average,
        break_even,
        unresolved,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_apparent_average_win_can_rely_on_one_week() {
        let a = assess(&[5., 1., 0., -2.]).unwrap();
        assert!((a.average - 1.).abs() < 1e-12);
        assert!((a.break_even.unwrap() - 1. / 7.).abs() < 1e-12);
        assert_eq!(a.results[1].weights, vec![0., 0.25, 0.25, 0.5]);
        assert_eq!(a.results[1].score, -0.75);
        assert!(a.unresolved);
    }
    #[test]
    fn ties_zero_floor_and_invalid_numbers() {
        assert_eq!(assess(&[2., 2., 2.]).unwrap().break_even, None);
        assert_eq!(assess(&[1., 0., 0., 1.]).unwrap().break_even, Some(0.5));
        assert_eq!(assess(&[-3., 3.]).unwrap().break_even, Some(0.));
        assert!(assess(&[4.]).is_err());
        assert!(assess(&[0., f64::NAN]).is_err());
        assert!(assess(&[f64::MAX, -f64::MAX]).is_err());
        assert!(Ranking::new(&[1., 3.]).unwrap().minimize(-0.1).is_err());
    }
    #[test]
    fn exhaustive_integer_weights_match_at_grid_radii() {
        // Three uniform atoms on a denominator of 12. Every putative extremum
        // returned by the algorithm is checked against all feasible weights.
        for a in -3..=3 {
            for b in -3..=3 {
                for c in -3..=3 {
                    let u = [a as f64, b as f64, c as f64];
                    let p = Ranking::new(&u).unwrap();
                    for radius in 0..=12 {
                        let ans = p.minimize(f64::from(radius) / 12.).unwrap();
                        let mut best = f64::INFINITY;
                        for i in 0..=12_i32 {
                            for j in 0..=12 - i {
                                let k = 12 - i - j;
                                if (i - 4).abs() + (j - 4).abs() + (k - 4).abs() <= 2 * radius {
                                    best = best.min(f64::from(i * a + j * b + k * c) / 12.);
                                }
                            }
                        }
                        assert!((best - ans.score).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
