//! Pre-outcome numerical diagnostics. No probabilities of an input error
//! are assumed. A wider interval is a warning, not a predicted error.
use super::{Forest, LEAF};

/// Possible values of one feature, including loss of the source.
#[derive(Clone, Copy, Debug)]
pub enum FeatureBand {
    Missing,
    Closed(f32, f32),
    OrMissing(f32, f32),
}
impl FeatureBand {
    fn valid(self) -> bool {
        match self {
            Self::Missing => true,
            Self::Closed(a, b) | Self::OrMissing(a, b) => a.is_finite() && b.is_finite() && a <= b,
        }
    }
    /// The branch criterion in inference is strictly less, never less or equal.
    fn branches(self, cut: f32, missing_left: bool) -> (bool, bool) {
        match self {
            Self::Missing => (missing_left, !missing_left),
            Self::Closed(a, b) => (a < cut, b >= cut),
            Self::OrMissing(a, b) => (a < cut || missing_left, b >= cut || !missing_left),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreBand {
    pub lower: f32,
    pub upper: f32,
    /// Number of trees in which the reachable leaf scores need not be identical.
    pub sensitive_trees: usize,
}

impl Forest {
    /// Conservative score envelope under a set of feature values supplied
    /// *before* verification. For logistic models this is in log-odds.
    /// Repeated splits and cross-tree correlations need not attain these
    /// endpoints. A degenerate envelope certifies an invariant prediction.
    /// The stack is explicit, even for a deep tree from a model artifact.
    pub fn score_band(&self, input: &[FeatureBand]) -> Result<ScoreBand, &'static str> {
        self.validate(input.len())?;
        if !input.iter().all(|q| q.valid()) {
            return Err("invalid input range");
        }
        let mut stack = Vec::new();
        let mut lower = 0.0_f64;
        let mut upper = 0.0_f64;
        let mut sensitive_trees = 0;
        for tree in &self.trees {
            let (mut l, mut h) = (f32::INFINITY, f32::NEG_INFINITY);
            stack.push(0_usize);
            while let Some(i) = stack.pop() {
                let n = tree[i];
                if n.feature == LEAF {
                    l = l.min(n.value);
                    h = h.max(n.value);
                } else {
                    let (left, right) = input[usize::from(n.feature)].branches(n.value, n.left == n.missing);
                    if left {
                        stack.push(usize::from(n.left));
                    }
                    if right {
                        stack.push(usize::from(n.right));
                    }
                }
            }
            sensitive_trees += usize::from(l < h);
            lower += f64::from(l);
            upper += f64::from(h);
        }
        let lower = (f64::from(self.base) + lower) as f32;
        let upper = (f64::from(self.base) + upper) as f32;
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err("unrepresentable score envelope");
        }
        Ok(ScoreBand {
            lower,
            upper,
            sensitive_trees,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Node;
    use super::*;
    use FeatureBand::*;

    fn m() -> Forest {
        Forest::new(
            0.5,
            vec![
                vec![Node::split(0, 1., 1, 2, 1), Node::leaf(-2.), Node::leaf(3.)],
                vec![
                    Node::split(1, 2., 1, 2, 2),
                    Node::leaf(-1.),
                    Node::split(0, 0., 3, 4, 4),
                    Node::leaf(5.),
                    Node::leaf(6.),
                ],
            ],
        )
    }
    #[test]
    fn routes_equality_missing_and_both_sides() {
        let f = m();
        for a in [f32::NAN, -2., -0., 1., 1.2] {
            for b in [f32::NAN, 1., 2., 3.] {
                let p = f.predict(&[a, b]);
                let fixed = |v: f32| if v.is_nan() { Missing } else { Closed(v, v) };
                let exact = f.score_band(&[fixed(a), fixed(b)]).unwrap();
                assert_eq!(
                    exact,
                    ScoreBand {
                        lower: p,
                        upper: p,
                        sensitive_trees: 0
                    }
                );
                let box_ = f.score_band(&[OrMissing(-2., 1.2), OrMissing(1., 3.)]).unwrap();
                assert!(box_.lower <= p && p <= box_.upper);
                assert_eq!(box_.sensitive_trees, 2);
            }
        }
        // The missing route is the opposite of the route taken at exactly the split.
        let wide = f.score_band(&[OrMissing(1., 1.), Closed(1., 1.)]).unwrap();
        assert_eq!(
            wide,
            ScoreBand {
                lower: -2.5,
                upper: 2.5,
                sensitive_trees: 1
            }
        );
    }

    #[test]
    fn band_rejects_incomplete_rows_invalid_ranges_and_overflow() {
        let f = m();
        assert!(f.score_band(&[Missing]).is_err());
        for bad in [Closed(1., 0.), Closed(f32::NAN, 1.), OrMissing(0., f32::INFINITY)] {
            assert!(f.score_band(&[Closed(-3., -2.), bad]).is_err());
        }
        let overflow = Forest::new(f32::MAX, vec![vec![Node::leaf(f32::MAX)]]);
        assert!(overflow.score_band(&[]).is_err());
    }
}
