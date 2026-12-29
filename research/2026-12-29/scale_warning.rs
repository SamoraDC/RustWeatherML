//! Decision bounds for Gaussian CRPS. No weather, fitting, or weights.
//! Before issuance: check only the two scales and the loss budget.
//! After measurement: compute the target and its exact supporting bounds.
#![forbid(unsafe_code)]
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};
#[path = "../../src/models/numeric.rs"]
pub mod numeric;

#[derive(Debug, Copy, Clone)]
struct Warning {
    old: f64,
    new: f64,
    ceiling: f64,
}

impl Warning {
    // Domain covers the positive forecast scales of this study and the synthetic stress grid.
    // A one-sided, upward rounded guard. Reject unknown non-finite quantities.
    fn issue(old: f64, new: f64, limit: f64) -> Option<Self> {
        if !old.is_finite() || !new.is_finite() || !limit.is_finite() || old <= 0. || old > new || limit < 0. {
            return None;
        }
        let ceiling = if new == old {
            0.
        } else {
            ((new - old).next_up() * 0.234f64.next_up()).next_up()
        };
        (ceiling <= limit).then_some(Self { old, new, ceiling })
    }
    fn measure(self, residual: f64) -> Option<[f64; 7]> {
        if !residual.is_finite() {
            return None;
        }
        let f = |s: f64| {
            let z = residual / s;
            // Standard normal routines of the local Rust project.
            let (pdf, cdf) = numeric::normal(z);
            let label = 1. / PI.sqrt() - 2. * pdf;
            let score = residual * (2. * cdf - 1.) - s * label;
            (label, score)
        };
        let (a, b) = f(self.old);
        let (c, d) = f(self.new);
        let delta = self.new - self.old;
        let row = [a, c, b, d, delta * c, b - d, delta * a];
        (row.iter().all(|v| v.is_finite()) && b >= 0. && d >= 0.).then_some(row)
    }
}
fn main() {
    let edge = LN_2.sqrt();
    println!("old,new,error,ceiling,label_base,label_proposal,old_loss,new_loss,lower,gain,upper");
    let zlist = [
        0.,
        0.01,
        0.25,
        0.5,
        FRAC_1_SQRT_2,
        edge - 1e-6,
        edge,
        edge + 1e-6,
        0.85,
        1.,
        1.25,
        1.5,
        2.,
        4.,
        8.,
        15.,
        25.,
        50.,
    ];
    for scale in [0.2, 0.5, 1., 2., 10.] {
        for amp in [0., 0.01, 0.1, 0.25, 1., 3.] {
            let next = scale * (1. + amp);
            let w = Warning::issue(scale, next, 10.).expect("finite trial");
            for z in zlist {
                for sign in [1., -1.] {
                    if z == 0. && sign < 0. {
                        continue;
                    }
                    let e = sign * scale * z;
                    let p = w.measure(e).unwrap();
                    assert!(p[4] <= p[5] + 1e-10 && p[5] <= p[6] + 1e-10);
                    assert!(p[5] >= -w.ceiling - 1e-10);
                    print!("{scale:.17e},{next:.17e},{e:.17e},{:.17e}", w.ceiling);
                    for s in p {
                        print!(",{s:.17e}");
                    }
                    println!();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_guard_needs_no_label() {
        assert!(Warning::issue(1., 1.1, 0.024).is_some());
        assert!(Warning::issue(1., 1.1, 0.023).is_none());
        assert!(Warning::issue(1., 1., 0.).is_some());
        assert!(Warning::issue(1., 1.00000000000001, 0.).is_none());
    }
    #[test]
    fn invalid_inputs() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Warning::issue(x, 1., 1.).is_none());
            assert!(Warning::issue(1., x, 1.).is_none());
            assert!(Warning::issue(1., 2., x).is_none());
            assert!(Warning::issue(1., 1.5, 1.).unwrap().measure(x).is_none());
        }
        for (s, t, b) in [(0., 1., 1.), (-1., 1., 1.), (2., 1., 1.), (1., 1., -1.)] {
            assert!(Warning::issue(s, t, b).is_none());
        }
    }
    #[test]
    fn worst_harm_at_median() {
        let w = Warning::issue(1., 1.25, 1.).unwrap();
        let p = w.measure(0.).unwrap();
        let exact = (2f64.sqrt() - 1.) / PI.sqrt() * 0.25;
        assert!((p[5] + exact).abs() < 1e-14 && exact < w.ceiling);
        for i in -300..=300 {
            assert!(w.measure(f64::from(i) / 10.).unwrap()[5] >= p[5] - 1e-12);
        }
    }
    #[test]
    fn changing_only_scale_is_symmetric() {
        let w = Warning::issue(1., 1.25, 1.).unwrap();
        let edge = LN_2.sqrt();
        assert!(w.measure(edge - 1e-6).unwrap()[0] < 0.);
        assert!(w.measure(edge + 1e-6).unwrap()[0] > 0.);
        let p = w.measure(edge).unwrap();
        assert!(p[0].abs() < 1e-14 && p[5] < 0.);
        for z in [0., 1., 2., 4., 16.] {
            let a = w.measure(z).unwrap();
            let b = w.measure(-z).unwrap();
            for (u, v) in a.iter().zip(b) {
                assert!((u - v).abs() < 1e-12);
            }
        }
    }
    #[test]
    fn a_favorable_initial_sign_alone_is_insufficient() {
        let p = Warning::issue(1., 1.25, 1.).unwrap().measure(0.85).unwrap();
        assert!(p[0] > 0. && p[5] < 0.);
    }
}
