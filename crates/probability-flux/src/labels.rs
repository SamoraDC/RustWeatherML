//! Sensitivity to changed outcomes in the last calibration stage.
//! One group is one (series, valid time), including every forecast lead.
//! The clock, covariates, pilot forecasts, eligibility and weights must stay
//! fixed. Bounds concern real arithmetic, with numerical evaluation in f64.

use crate::{
    risk::linear, Clock, Error, Flux, Input, OptimumBand, Outcome, Schema, StableFit, Trainer, BUDGET, CELLS, EDGES,
    RIDGE,
};
use std::{cmp::Reverse, collections::BinaryHeap};

/// Magnitudes allowed for a change to a shared training outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelChange {
    /// The finite symmetric limit chosen before observing any rows.
    Limited,
    /// Any finite replacement value, including one far outside the old range.
    Arbitrary,
}

/// Upper bounds for any admissible set of changed observations. The sets
/// maximizing each term may be different. No observed outcomes are stored.
#[derive(Debug, Clone, Copy)]
pub struct LabelImpact {
    /// Coefficient of the square root of the quadratic displacement.
    pub slope: f64,
    /// Uniform bound from the feasible profile budgets, in target units.
    pub ceiling: f64,
    /// Upper bound on quadratic displacement, including both optimization gaps.
    pub energy: f64,
}

/// Raw charges in order of decreasing size, using just the largest k.
/// Unsigned bit order agrees with numeric order on finite positive f64.
#[derive(Default)]
struct Largest(BinaryHeap<Reverse<u64>>);
impl Largest {
    fn add(&mut self, cap: usize, value: f64) {
        if cap == 0 || value == 0. {
            return;
        }
        debug_assert!(value.is_finite() && value > 0.);
        let key = Reverse(value.to_bits());
        if self.0.len() < cap {
            self.0.push(key);
        } else if let Some(mut min) = self.0.peek_mut() {
            if key < *min {
                *min = key;
            }
        }
    }

    fn sums(self, weight: f64) -> Result<Vec<f64>, Error> {
        let mut total = 0.;
        let mut out = vec![0.];
        for raw in self.0.into_sorted_vec() {
            total += f64::from_bits(raw.0) / weight;
            if !total.is_finite() {
                return Err(Error::Numerical);
            }
            out.push(total);
        }
        Ok(out)
    }
}

// Direction 0 is down, 1 is up. Keep both until every lead has been seen.
// Columns are the ridge coefficient and the absolute profile budget.
type Charge = [[f64; 2]; 2];
type Group = [Charge; 2];

/// Also valid when the upper or lower endpoint would overflow. Work in
/// standardized coordinates, and use the whole rank range on overflow.
fn endpoints(case: Input<'_>, y: f64, v: f64, change: f64) -> [f64; 2] {
    if change == 0. {
        return [v, v];
    }
    let a = case.pilot.scale();
    let z = (y - case.pilot.center()) / a;
    let h = change / a;
    if !(z.is_finite() && h.is_finite()) {
        return [0., 1.];
    }
    [z - h, z + h].map(|t| {
        if t < 0. {
            let e = t.exp();
            e / (1. + e)
        } else {
            1. / (1. + (-t).exp())
        }
    })
}

fn row_cost(before: &Flux, after: &Flux, norm: [f64; 2], scale_weight: f64) -> [f64; 2] {
    let mut d = [0.; CELLS];
    for i in (0..EDGES).rev() {
        d[i] = d[i + 1] + (after[i] - before[i]).abs();
    }
    let m = d.iter().sum::<f64>() / CELLS as f64;
    let sd = (d.iter().map(|v| (v - m).powi(2)).sum::<f64>() / CELLS as f64).sqrt();
    let mad = d.iter().map(|v| (v - d[CELLS / 2]).abs()).sum::<f64>() / CELLS as f64;
    [
        scale_weight * sd * norm[0] / RIDGE.sqrt(),
        scale_weight * mad * norm[1] * (2. * BUDGET),
    ]
}

/// Optional front end to Trainer. Additional storage is O(max_groups).
/// A revision can touch every lead for the same measurement, once.
pub struct LabelTrainer {
    base: Trainer,
    max_groups: usize,
    limit: f64,
    last: Option<(u32, i64)>,
    pending: Group,
    largest: [[Largest; 2]; 2],
    groups: u64,
}

impl LabelTrainer {
    /// Fix the maximum number of changed outcomes and one finite magnitude
    /// limit in target units. The unrestricted stress is tracked in parallel.
    pub fn new(schema: Schema, before: i64, clock: Clock, max_groups: usize, limit: f64) -> Result<Self, Error> {
        if !(limit >= 0. && limit.is_finite()) {
            return Err(Error::InvalidRevision);
        }
        Ok(Self {
            base: Trainer::new(schema, before, clock),
            max_groups,
            limit,
            last: None,
            pending: Group::default(),
            largest: Default::default(),
            groups: 0,
        })
    }

    fn flush(&mut self) {
        if self.last.is_some() {
            for j in 0..2 {
                for k in 0..2 {
                    let value = self.pending[j][0][k].max(self.pending[j][1][k]);
                    self.largest[j][k].add(self.max_groups, value);
                }
            }
            self.groups += 1;
        }
    }

    pub fn observations(&self) -> u64 {
        self.base.observations()
    }

    /// Same ordering, receipt and key checks as Trainer::observe.
    /// Rejected rows do not change the trainer or the revision summaries.
    pub fn observe(&mut self, case: Input<'_>, truth: Outcome, weight: f64) -> Result<(), Error> {
        if !(weight.is_finite() && weight > 0.) {
            return Err(Error::Weight);
        }
        let key = (truth.series, truth.valid);
        let changed = self.last != Some(key);
        let mut next = if changed { Group::default() } else { self.pending };
        let v = case.pilot.rank(truth.value)?;
        let original = linear(v);
        let norm = [
            case.x.iter().fold(0_f64, |a, x| a.hypot(*x)),
            case.x.iter().fold(0_f64, |a, x| a.max(x.abs())),
        ];
        for (j, pair) in [endpoints(case, truth.value, v, self.limit), [0., 1.]]
            .into_iter()
            .enumerate()
        {
            for (s, r) in pair.into_iter().enumerate() {
                let cost = row_cost(&original, &linear(r), norm, case.pilot.scale() * weight);
                for k in 0..2 {
                    next[j][s][k] += cost[k];
                    if !next[j][s][k].is_finite() {
                        return Err(Error::Numerical);
                    }
                }
            }
        }
        self.base.observe(case, truth, weight)?;
        if changed {
            self.flush();
        }
        self.pending = next;
        self.last = Some(key);
        Ok(())
    }

    pub fn fit(mut self) -> Result<LabelFit, Error> {
        self.flush();
        let fitted = self.base.fit_with_stability()?;
        let weight = fitted.report().weight;
        let [[s0, c0], [s1, c1]] = self.largest;
        let sums = [
            [s0.sums(weight)?, c0.sums(weight)?],
            [s1.sums(weight)?, c1.sums(weight)?],
        ];
        Ok(LabelFit {
            fitted,
            sums,
            max_groups: self.max_groups,
            limit: self.limit,
            groups: self.groups,
        })
    }
}

/// A regular StableFit together with training-label sensitivity. The model
/// bytes alone cannot reconstruct this additional local diagnostic.
#[derive(Debug)]
pub struct LabelFit {
    fitted: StableFit,
    sums: [[Vec<f64>; 2]; 2],
    max_groups: usize,
    groups: u64,
    limit: f64,
}
impl LabelFit {
    pub fn original(&self) -> &StableFit {
        &self.fitted
    }
    pub fn groups(&self) -> u64 {
        self.groups
    }
    pub fn limit(&self) -> f64 {
        self.limit
    }
    pub fn max_groups(&self) -> usize {
        self.max_groups
    }

    /// A second gap of zero specifies a mathematical optimizer of the
    /// revised problem. For another finite fit include its actual gap or
    /// a valid upper bound instead. Never assume a finite refit has zero gap.
    pub fn impact(&self, k: usize, change: LabelChange, second_gap: f64) -> Result<LabelImpact, Error> {
        if k > self.max_groups || !(second_gap >= 0. && second_gap.is_finite()) {
            return Err(Error::InvalidRevision);
        }
        let j = usize::from(change == LabelChange::Arbitrary);
        let get = |a: &Vec<f64>| a[k.min(a.len() - 1)];
        let slope = get(&self.sums[j][0]);
        let ceiling = get(&self.sums[j][1]);
        let base = 0.5 * self.fitted.report().gap + 0.5 * second_gap;
        let root = slope * 0.5 + (slope * 0.5).hypot(base.sqrt());
        let energy = (ceiling + base).min(root * root).max(base);
        if !energy.is_finite() || !base.is_finite() {
            return Err(Error::Numerical);
        }
        Ok(LabelImpact { slope, ceiling, energy })
    }

    /// Effects of label changes and incomplete optimization at this input.
    /// Not a prediction interval for the future observation.
    pub fn band(&self, case: Input<'_>, k: usize, change: LabelChange, second_gap: f64) -> Result<OptimumBand, Error> {
        self.fitted
            .band_with_energy(case, self.impact(k, change, second_gap)?.energy)
    }
}
