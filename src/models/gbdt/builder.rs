//! Histogram boosting with deterministic row and feature sampling and best-first growth.
//! All bin boundaries, intercepts and scores come from the supplied training rows.
//! No validation labels enter this code. See research/2026-12-29/calendar.md.
use super::{Forest, Node};
use crate::models::numeric::Dice;
use rayon::prelude::*;

/// A column-major feature matrix.
#[derive(Clone)]
pub struct Columns {
    columns: Vec<Vec<f32>>,
}

impl Columns {
    pub fn with_capacity(rows: usize, cols: usize) -> Self {
        Self {
            columns: (0..cols).map(|_| Vec::with_capacity(rows)).collect(),
        }
    }

    pub fn push(&mut self, row: &[f32]) {
        assert_eq!(row.len(), self.columns.len(), "row width");
        self.columns.iter_mut().zip(row).for_each(|(c, v)| c.push(*v));
    }

    pub fn rows(&self) -> usize {
        self.columns.first().map_or(0, Vec::len)
    }

    pub fn get(&self, row: usize, column: usize) -> f32 {
        self.columns[column][row]
    }

    pub fn row(&self, i: usize) -> Vec<f32> {
        self.columns.iter().map(|c| c[i]).collect()
    }

    pub fn predict(&self, forest: &Forest) -> Vec<f32> {
        (0..self.rows())
            .into_par_iter()
            .with_min_len(256)
            .map(|i| forest.predict(&self.row(i)))
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Loss {
    Squared,
    /// Targets are 0 or 1; predictions are log-odds.
    Logistic,
}

#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub trees: usize,
    pub learning_rate: f32,
    pub leaves: usize,
    /// Minimum number of rows (squared loss) or summed hessian (logistic) per leaf.
    pub min_leaf: f32,
    pub l2: f32,
    /// Fraction of rows and of columns seen by each tree.
    pub rows: f32,
    pub columns: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            trees: 500,
            learning_rate: 0.05,
            leaves: 63,
            min_leaf: 300.0,
            l2: 5.0,
            rows: 0.7,
            columns: 0.7,
        }
    }
}

pub fn fit(x: &Columns, y: &[f64], params: &Params, loss: Loss) -> Forest {
    let all: Vec<u32> = (0..u32::try_from(x.rows()).expect("too many rows")).collect();
    fit_rows(x, y, &all, params, loss)
}

/// Fits on a subset of rows. Targets outside the subset may be absent.
pub fn fit_rows(x: &Columns, y: &[f64], rows: &[u32], params: &Params, loss: Loss) -> Forest {
    boost(x, y, rows, params, loss).0
}

/// Return the running training scores from the binned traversal, for comparison with raw inference.
pub fn fit_with_reference(x: &Columns, y: &[f64], params: &Params, loss: Loss) -> (Forest, Vec<f64>) {
    let all: Vec<u32> = (0..u32::try_from(x.rows()).expect("too many rows")).collect();
    let (forest, scores, _) = boost(x, y, &all, params, loss);
    (forest, scores)
}

/// Counts on the rows drawn by the logistic trees, not on evaluation labels.
#[derive(Clone, Copy, Default, Debug)]
pub struct StepAudit {
    pub logistic_leaves: usize,
    pub reduced_steps: usize,
    pub suppressed_steps: usize,
}

pub fn fit_with_audit(x: &Columns, y: &[f64], params: &Params, loss: Loss) -> (Forest, StepAudit) {
    let rows: Vec<u32> = (0..u32::try_from(x.rows()).expect("too many rows")).collect();
    let (model, _, audit) = boost(x, y, &rows, params, loss);
    (model, audit)
}

/// A global upper bound on the change in *true* logistic training loss:
/// n·v²/8 − g·v. Check v after rounding. Only when necessary use the
/// minimizer of that upper bound. See Formal.TreeRisk and Amendment 51e.
fn guarded_step(g: f64, n: u32, v: f32, audit: &mut StepAudit) -> f32 {
    assert!(n > 0 && g.is_finite());
    audit.logistic_leaves += 1;
    let safe = |step: f32| {
        let z = f64::from(step);
        z.is_finite() && f64::from(n) * z * z <= 8. * g * z
    };
    if safe(v) {
        return v;
    }
    audit.reduced_steps += 1;
    let fallback = (4. * g / f64::from(n)) as f32;
    if safe(fallback) {
        fallback
    } else {
        audit.suppressed_steps += 1;
        0.
    }
}

const BINS: usize = 128;
const DEPTH: usize = 12;
const SEED: u64 = 7;

/// Zero is missing. For k > 0, bin k starts at cuts[k - 1], inclusively.
/// A split at the minimum can isolate missing values even in an otherwise constant feature.
struct Feature {
    cuts: Vec<f32>,
    bins: Vec<u8>,
}

impl Feature {
    fn from_rows(values: &[f32], rows: &[u32]) -> Self {
        let selected = || rows.iter().map(|&r| values[r as usize]);
        let mut sorted: Vec<f32> = selected().filter(|x| !x.is_nan()).collect();
        assert!(sorted.iter().all(|v| v.is_finite()), "infinite feature");
        sorted.sort_unstable_by(f32::total_cmp);
        let count = sorted.len().min(BINS - 1);
        // Only quantile ranks of finite training values, with exact support for low cardinality.
        let mut cuts: Vec<_> = (0..count).map(|k| sorted[k * sorted.len() / count]).collect();
        cuts.dedup();
        sorted.dedup();
        if sorted.len() < BINS {
            cuts = sorted;
        }
        let bins = selected().map(|x| cuts.partition_point(|c| *c <= x) as u8).collect();
        Self { cuts, bins }
    }
}

#[derive(Default, Copy, Clone)]
struct Sums {
    // Negative gradient and nonnegative curvature.
    g: f64,
    h: f64,
}

impl std::ops::Add for Sums {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self {
            g: self.g + r.g,
            h: self.h + r.h,
        }
    }
}
impl std::ops::Sub for Sums {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self {
            g: self.g - r.g,
            h: self.h - r.h,
        }
    }
}

impl Sums {
    fn step(self, p: &Params) -> f64 {
        self.g / (self.h + f64::from(p.l2)).max(1e-12)
    }

    fn worth(self, p: &Params) -> f64 {
        self.g * self.step(p)
    }
}

type Histogram = [Sums; BINS];

#[derive(Copy, Clone)]
struct Split {
    feature: usize,
    cut: u8,
    missing_left: bool,
    gain: f64,
    left: Sums,
}

impl Split {
    #[inline]
    fn left(self, value: u8) -> bool {
        if value == 0 {
            self.missing_left
        } else {
            value < self.cut
        }
    }
}

/// A tree sees a fixed random subset of features. Each child's histograms have the same ordering.
struct Sample<'a> {
    params: &'a Params,
    features: &'a [Feature],
    which: &'a [usize],
    derivatives: &'a [Sums],
}

struct Work {
    node: usize,
    depth: usize,
    total: Sums,
    rows: Vec<u32>,
    hist: Vec<Histogram>,
    split: Split,
}

impl Sample<'_> {
    fn accumulate(&self, rows: &[u32]) -> Vec<Histogram> {
        let mut hist = vec![[Sums::default(); BINS]; self.which.len()];
        let one = |(out, &j): (&mut Histogram, &usize)| {
            let bins = &self.features[j].bins;
            for &row in rows {
                let i = row as usize;
                let h = &mut out[bins[i] as usize];
                *h = *h + self.derivatives[i];
            }
        };
        if rows.len() >= 8192 {
            hist.par_iter_mut().zip(self.which).for_each(one);
        } else {
            hist.iter_mut().zip(self.which).for_each(one);
        }
        hist
    }

    fn choose(&self, all: Sums, hist: &[Histogram]) -> Option<Split> {
        let p = self.params;
        let floor = f64::from(p.min_leaf);
        if all.h < 2.0 * floor {
            return None;
        }
        let parent = all.worth(p);
        let mut best = None;
        let mut top = 1e-12 * (1.0 + parent);
        for (&feature, bins) in self.which.iter().zip(hist) {
            let missing = bins[0];
            let mut prefix = Sums::default();
            for cut in 1..=self.features[feature].cuts.len() {
                // Strict gain comparison also fixes ties, independent of thread count.
                for missing_left in [false, true] {
                    if missing_left && missing.h == 0.0 {
                        break;
                    }
                    let left = if missing_left { prefix + missing } else { prefix };
                    let right = all - left;
                    if left.h < floor || right.h < floor {
                        continue;
                    }
                    let gain = left.worth(p) + right.worth(p) - parent;
                    if gain > top {
                        best = Some(Split {
                            feature,
                            cut: cut as u8,
                            missing_left,
                            gain,
                            left,
                        });
                        top = gain;
                    }
                }
                prefix = prefix + bins[cut];
            }
        }
        best
    }

    fn tree(&self, rows: Vec<u32>, score: &mut [f64], loss: Loss, audit: &mut StepAudit) -> Vec<Node> {
        let p = self.params;
        let check = matches!(loss, Loss::Logistic).then(|| rows.clone());
        let leaf = |s: Sums| Node::leaf((f64::from(p.learning_rate) * s.step(p)) as f32);
        let total = rows
            .iter()
            .fold(Sums::default(), |sum, &r| sum + self.derivatives[r as usize]);
        let mut tree = vec![leaf(total)];
        let mut routes = vec![None];
        let mut queue = Vec::new();
        if p.leaves > 1 {
            let hist = self.accumulate(&rows);
            if let Some(split) = self.choose(total, &hist) {
                queue.push(Work {
                    node: 0,
                    depth: 0,
                    total,
                    rows,
                    hist,
                    split,
                });
            }
        }
        while !queue.is_empty() && tree.len() < 2 * p.leaves - 1 {
            let next = (0..queue.len())
                .max_by(|&a, &b| queue[a].split.gain.total_cmp(&queue[b].split.gain))
                .unwrap();
            let Work {
                node,
                depth,
                total,
                rows,
                hist,
                split: s,
            } = queue.swap_remove(next);
            let feature = &self.features[s.feature];
            let l = tree.len() as u16;
            let r = l + 1;
            let threshold = feature.cuts[s.cut as usize - 1];
            tree[node] = Node::split(s.feature as u16, threshold, l, r, if s.missing_left { l } else { r });
            routes[node] = Some(s);
            let right = total - s.left;
            tree.extend([leaf(s.left), leaf(right)]);
            routes.extend([None, None]);
            if depth + 1 >= DEPTH || tree.len() == 2 * p.leaves - 1 {
                continue;
            }

            let (mut left, mut other) = (Vec::with_capacity(rows.len() / 2), Vec::with_capacity(rows.len() / 2));
            for row in rows {
                if s.left(feature.bins[row as usize]) {
                    left.push(row)
                } else {
                    other.push(row)
                }
            }
            // Read the smaller child once. The other is the parent minus that child.
            let (mut small, mut large) = ((l, left, s.left), (r, other, right));
            if small.1.len() > large.1.len() {
                std::mem::swap(&mut small, &mut large);
            }
            let part = self.accumulate(&small.1);
            let mut rest = hist;
            for (a, b) in rest.iter_mut().flatten().zip(part.iter().flatten()) {
                *a = *a - *b;
            }
            for ((id, rows, total), hist) in [(small, part), (large, rest)] {
                if let Some(split) = self.choose(total, &hist) {
                    queue.push(Work {
                        node: id as usize,
                        depth: depth + 1,
                        total,
                        rows,
                        hist,
                        split,
                    });
                }
            }
        }
        // The same binned route is used to check the step and to update the running scores.
        // Forest::predict remains a separate traversal on unbinned features.
        let index = |tree: &[Node], i: usize| {
            let mut node = 0;
            while let Some(s) = routes[node] {
                let bin = self.features[s.feature].bins[i];
                node = if s.left(bin) { tree[node].left } else { tree[node].right } as usize;
            }
            node
        };
        if let Some(sample) = check {
            let mut totals = vec![(0_u32, 0.0_f64); tree.len()];
            for i in sample {
                let i = i as usize;
                let (n, g) = &mut totals[index(&tree, i)];
                *n += 1;
                *g += self.derivatives[i].g;
            }
            for (leaf, (n, g)) in tree.iter_mut().zip(totals) {
                if leaf.feature == super::LEAF {
                    leaf.value = guarded_step(g, n, leaf.value, audit);
                }
            }
        }
        // Update every fitting row, even rows outside this tree's sample.
        let update = |(i, value): (usize, &mut f64)| {
            *value += f64::from(tree[index(&tree, i)].value);
        };
        if score.len() >= 8192 {
            score.par_iter_mut().enumerate().with_min_len(2048).for_each(update);
        } else {
            score.iter_mut().enumerate().for_each(update);
        }
        tree
    }
}

fn boost(x: &Columns, y: &[f64], rows: &[u32], p: &Params, loss: Loss) -> (Forest, Vec<f64>, StepAudit) {
    let mut audit = StepAudit::default();
    assert_eq!(x.rows(), y.len(), "one target per row");
    assert!(
        !rows.is_empty() && rows.len() <= u32::MAX as usize,
        "invalid training rows"
    );
    assert!((1..=u16::MAX as usize).contains(&x.columns.len()));
    assert!((1..=32768).contains(&p.leaves));
    assert!(p.min_leaf.is_finite() && p.min_leaf > 0.0 && p.l2.is_finite() && p.l2 >= 0.0);
    assert!(p.rows > 0. && p.rows <= 1. && p.columns > 0. && p.columns <= 1.);
    assert!(p.learning_rate > 0. && p.learning_rate <= 1.);
    let target: Vec<_> = rows.iter().map(|&r| y[r as usize]).collect();
    assert!(target.iter().all(|v| v.is_finite()), "missing training target");
    let mean = target.iter().sum::<f64>() / target.len() as f64;
    let base = match loss {
        Loss::Squared => mean,
        Loss::Logistic => {
            assert!(target.iter().all(|&v| v == 0. || v == 1.));
            let prob = mean.clamp(1e-6, 1.0 - 1e-6);
            (prob / (1.0 - prob)).ln()
        }
    } as f32;
    assert!(base.is_finite());
    let mut score = vec![f64::from(base); rows.len()];
    let mut forest = Forest::constant(base);
    if target.iter().all(|y| y == &target[0]) {
        return (forest, score, audit);
    }
    let features: Vec<_> = x.columns.par_iter().map(|c| Feature::from_rows(c, rows)).collect();
    let mut dice = Dice::new(SEED);
    let mut derivatives = vec![Sums::default(); rows.len()];
    let take = ((p.columns * features.len() as f64).round() as usize).max(1);
    for _ in 0..p.trees {
        let mut which: Vec<usize> = (0..features.len()).collect();
        for i in 0..take {
            let j = i + dice.below(which.len() - i);
            which.swap(i, j);
        }
        which.truncate(take);
        which.sort_unstable();
        let mut sample = Vec::with_capacity(rows.len());
        for i in 0..target.len() {
            if dice.unit() >= p.rows {
                continue;
            }
            derivatives[i] = match loss {
                Loss::Squared => Sums {
                    g: target[i] - score[i],
                    h: 1.0,
                },
                Loss::Logistic => {
                    let prob = 1.0 / (1.0 + (-score[i]).exp());
                    Sums {
                        g: target[i] - prob,
                        h: prob * (1.0 - prob),
                    }
                }
            };
            sample.push(i as u32);
        }
        if sample.is_empty() {
            continue;
        }
        let batch = Sample {
            params: p,
            features: &features,
            which: &which,
            derivatives: &derivatives,
        };
        forest.trees.push(batch.tree(sample, &mut score, loss, &mut audit));
    }
    assert!(
        score.iter().all(|s| (*s as f32).is_finite()),
        "nonfinite boosting result"
    );
    (forest, score, audit)
}
