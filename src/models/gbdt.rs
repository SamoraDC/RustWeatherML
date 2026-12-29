//! Gradient-boosted regression trees.
//!
//! Native Rust training lives behind the train feature. Prediction needs only
//! the serialized splits, learned missing routes and leaf scores.
use serde::{Deserialize, Serialize};

mod sensitivity;
pub use sensitivity::{FeatureBand, ScoreBand};

const LEAF: u16 = u16::MAX;

/// One tree node. Children are positions inside the same tree.
#[derive(Debug, Clone, Copy)]
pub struct Node {
    feature: u16,
    /// Split threshold, or the output when the node is a leaf.
    value: f32,
    left: u16,
    right: u16,
    missing: u16,
}

impl Node {
    pub fn leaf(value: f32) -> Self {
        Self {
            feature: LEAF,
            value,
            left: 0,
            right: 0,
            missing: 0,
        }
    }

    /// Rows with `row[feature] < threshold` go left, NaN goes to `missing`.
    pub fn split(feature: u16, threshold: f32, left: u16, right: u16, missing: u16) -> Self {
        Self {
            feature,
            value: threshold,
            left,
            right,
            missing,
        }
    }
}

/// A sum of trees. Stored on disk as parallel arrays, which compress well.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Packed", into = "Packed")]
pub struct Forest {
    base: f32,
    trees: Vec<Vec<Node>>,
}

impl Forest {
    pub fn new(base: f32, trees: Vec<Vec<Node>>) -> Self {
        let model = Self { base, trees };
        model.validate(usize::from(LEAF)).expect("invalid regression forest");
        model
    }

    /// A model that always answers `value`.
    pub fn constant(value: f32) -> Self {
        Self::new(value, Vec::new())
    }

    /// Validate the graph before any traversal or prediction. An arbitrary
    /// model file must not be able to create a cycle, cross tree boundaries,
    /// invent an extra missing branch or index a nonexistent feature.
    pub fn validate(&self, width: usize) -> Result<(), &'static str> {
        if !self.base.is_finite() {
            return Err("nonfinite intercept");
        }
        for tree in &self.trees {
            if tree.is_empty() || tree.len() > usize::from(u16::MAX) {
                return Err("invalid tree size");
            }
            let mut seen = vec![false; tree.len()];
            let mut pending = vec![0usize];
            while let Some(i) = pending.pop() {
                let node = tree.get(i).ok_or("child outside tree")?;
                if std::mem::replace(&mut seen[i], true) {
                    return Err("cycle or shared descendant");
                }
                if !node.value.is_finite() {
                    return Err("nonfinite tree weight");
                }
                if node.feature != LEAF {
                    if usize::from(node.feature) >= width {
                        return Err("feature outside row");
                    }
                    if node.missing != node.left && node.missing != node.right {
                        return Err("invalid missing route");
                    }
                    pending.extend([node.left as usize, node.right as usize]);
                }
            }
            if !seen.iter().all(|v| *v) {
                return Err("unreachable tree node");
            }
        }
        Ok(())
    }

    pub fn trees(&self) -> usize {
        self.trees.len()
    }

    pub fn predict(&self, row: &[f32]) -> f32 {
        let leaf = |tree: &Vec<Node>| {
            let mut node = tree[0];
            while node.feature != LEAF {
                let x = row[usize::from(node.feature)];
                let next = if x.is_nan() {
                    node.missing
                } else if x < node.value {
                    node.left
                } else {
                    node.right
                };
                node = tree[usize::from(next)];
            }
            f64::from(node.value)
        };
        (f64::from(self.base) + self.trees.iter().map(leaf).sum::<f64>()) as f32
    }
}

#[derive(Serialize, Deserialize)]
struct Packed {
    base: f32,
    /// Number of nodes of each tree.
    sizes: Vec<u16>,
    /// Split feature, or -1 for a leaf.
    feature: Vec<i32>,
    value: Vec<f32>,
    left: Vec<u16>,
    right: Vec<u16>,
    missing: Vec<u16>,
}

impl From<Forest> for Packed {
    fn from(f: Forest) -> Self {
        let nodes = || f.trees.iter().flatten();
        Self {
            base: f.base,
            sizes: f.trees.iter().map(|t| t.len() as u16).collect(),
            feature: nodes()
                .map(|n| if n.feature == LEAF { -1 } else { i32::from(n.feature) })
                .collect(),
            value: nodes().map(|n| n.value).collect(),
            left: nodes().map(|n| n.left).collect(),
            right: nodes().map(|n| n.right).collect(),
            missing: nodes().map(|n| n.missing).collect(),
        }
    }
}

impl TryFrom<Packed> for Forest {
    type Error = &'static str;
    fn try_from(p: Packed) -> Result<Self, Self::Error> {
        let n = p.feature.len();
        if [p.value.len(), p.left.len(), p.right.len(), p.missing.len()]
            .iter()
            .any(|k| *k != n)
            || p.sizes.iter().map(|&s| usize::from(s)).sum::<usize>() != n
        {
            return Err("inconsistent packed lengths");
        }
        if p.feature.iter().any(|&j| !(-1..i32::from(LEAF)).contains(&j)) {
            return Err("invalid feature encoding");
        }
        let mut nodes = (0..p.feature.len()).map(|i| Node {
            feature: u16::try_from(p.feature[i]).unwrap_or(LEAF),
            value: p.value[i],
            left: p.left[i],
            right: p.right[i],
            missing: p.missing[i],
        });
        let trees = p
            .sizes
            .iter()
            .map(|&n| nodes.by_ref().take(usize::from(n)).collect())
            .collect();
        let model = Self { base: p.base, trees };
        model.validate(usize::from(LEAF))?;
        Ok(model)
    }
}

#[cfg(feature = "train")]
pub use training::*;

#[cfg(feature = "train")]
#[path = "gbdt/builder.rs"]
mod training;
