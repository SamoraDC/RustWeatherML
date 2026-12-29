//! Paired verification when the instrument reports a coarsened temperature.
//!
//! One unknown value is shared by all leads aimed at the same reading. The
//! adversary may choose different values for different station-hours. Compare
//! the reference and candidate on the *same* physical temperature. Quantities
//! are summed over the forecasts for one reading. Divide only after aggregating.
//!
//! This computes extrema of piecewise linear functions and step functions in
//! real arithmetic, evaluated here in f64. These are sensitivity ranges, not
//! confidence or prediction intervals. The assumed sensor band is external.

#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub reference: f64,
    pub candidate: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Range {
    pub low: f64,
    pub reported: f64,
    pub uniform: f64,
    pub high: f64,
}

impl Range {
    pub fn values(self) -> [f64; 4] {
        [self.low, self.reported, self.uniform, self.high]
    }
}

/// All three use a positive improvement convention. A hit improvement of
/// one means the new forecast was within tolerance while the old one missed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sensitivity {
    pub absolute: Range,
    pub squared: Range,
    pub hits: Range,
}

fn average_abs(x: f64, r: f64) -> f64 {
    if x.abs() >= r {
        x.abs()
    } else {
        (x * x + r * r) / (2. * r)
    }
}
fn fraction(x: f64, r: f64, tol: f64) -> f64 {
    if r == 0. {
        return f64::from(x.abs() <= tol);
    }
    ((x + tol).min(r) - (x - tol).max(-r)).max(0.) / (2. * r)
}

/// For a continuous piecewise linear function the vertices suffice. The hit
/// count must also inspect one-sided limits at the discontinuities. This
/// accounts for inclusive endpoints even if two thresholds coincide.
pub fn compare(y: f64, radius: f64, tolerance: f64, pairs: &[Pair]) -> Option<Sensitivity> {
    if pairs.is_empty()
        || !(-200.0..=200.).contains(&y)
        || !(0.0..=200.).contains(&radius)
        || !(0.0..=200.).contains(&tolerance)
        || pairs
            .iter()
            .any(|p| [p.reference, p.candidate].iter().any(|v| !(-200.0..=200.).contains(v)))
    {
        return None;
    }
    let r = radius;
    let t = tolerance;
    let mut out = Sensitivity::default();
    let mut signed_step = 0.;
    let mut breaks = Vec::with_capacity(6 * pairs.len() + 3);
    breaks.extend([-r, 0., r]);
    // Work relative to the label. The squared advantage has slope 2 * sum(b-a).
    for p in pairs {
        let a = p.reference - y;
        let b = p.candidate - y;
        for x in [a, b] {
            breaks.extend([x - t, x, x + t].into_iter().filter(|v| v.abs() <= r));
        }
        out.absolute.reported += a.abs() - b.abs();
        out.absolute.uniform += average_abs(a, r) - average_abs(b, r);
        out.squared.reported += (a - b) * (a + b);
        signed_step += b - a;
        out.hits.reported += f64::from(b.abs() <= t) - f64::from(a.abs() <= t);
        out.hits.uniform += fraction(b, r, t) - fraction(a, r, t);
    }
    out.squared.uniform = out.squared.reported;
    out.squared.low = out.squared.reported - 2. * r * signed_step.abs();
    out.squared.high = out.squared.reported + 2. * r * signed_step.abs();
    out.absolute.low = out.absolute.reported;
    out.absolute.high = out.absolute.reported;
    out.hits.low = out.hits.reported;
    out.hits.high = out.hits.reported;
    for z in breaks {
        let mut abs = 0.;
        let mut hits = [0.; 3];
        for p in pairs {
            let a = p.reference - y;
            let b = p.candidate - y;
            abs += (a - z).abs() - (b - z).abs();
            for (x, sgn) in [(a, -1.), (b, 1.)] {
                hits[0] += sgn * f64::from(x - t <= z && z <= x + t);
                hits[1] += sgn * f64::from(x - t < z && z <= x + t);
                hits[2] += sgn * f64::from(x - t <= z && z < x + t);
            }
        }
        out.absolute.low = out.absolute.low.min(abs);
        out.absolute.high = out.absolute.high.max(abs);
        for (v, available) in hits.into_iter().zip([true, z > -r, z < r]) {
            if available {
                out.hits.low = out.hits.low.min(v);
                out.hits.high = out.hits.high.max(v);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(a: f64, b: f64) -> Pair {
        Pair {
            reference: a,
            candidate: b,
        }
    }

    #[test]
    fn opposite_changes_cannot_each_get_their_own_temperature() {
        let both = compare(20., 0.5, 1., &[pair(19., 20.), pair(20., 19.)]).unwrap();
        for r in [both.absolute, both.squared, both.hits] {
            assert_eq!(r.values(), [0.; 4])
        }
        assert!(compare(20., 0.5, 1., &[pair(19., 20.)]).unwrap().squared.high > 0.);
    }

    #[test]
    fn equality_is_a_hit_even_for_two_touching_intervals() {
        let out = compare(0., 0.5, 1., &[pair(3., -1.), pair(3., 1.)]).unwrap();
        assert_eq!(out.hits.values(), [1., 2., 1., 2.]);
        let zero = compare(0., 0., 0., &[pair(2., 0.)]).unwrap();
        assert_eq!(zero.hits.values(), [1.; 4]);
        assert_eq!(zero.squared.values(), [4.; 4]);
        assert_eq!(zero.absolute.values(), [2.; 4]);
    }

    #[test]
    fn exhaustive_small_grid_agrees_with_all_vertices_and_gaps() {
        for a in -5..=5 {
            for b in -5..=5 {
                for d in 0..=4 {
                    let p = [pair(a as f64 / 4., b as f64 / 4.), pair(0.25, -0.5)];
                    let t = d as f64 / 4.;
                    let got = compare(0., 0.5, t, &p).unwrap();
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for j in -4..=4 {
                        let z = j as f64 / 8.;
                        let values = |f: fn(f64, f64) -> f64| {
                            p.iter()
                                .map(|x| f(x.reference - z, t) - f(x.candidate - z, t))
                                .sum::<f64>()
                        };
                        let scores = [
                            values(|x, _| x.abs()),
                            values(|x, _| x * x),
                            values(|x, t| f64::from(x.abs() > t)),
                        ];
                        for k in 0..3 {
                            lo[k] = lo[k].min(scores[k]);
                            hi[k] = hi[k].max(scores[k]);
                        }
                    }
                    for (k, r) in [got.absolute, got.squared, got.hits].iter().enumerate() {
                        assert_eq!([r.low, r.high], [lo[k], hi[k]]);
                        assert!((r.low..=r.high).contains(&r.uniform));
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_data_does_not_turn_into_a_zero_error() {
        for z in [-1., f64::INFINITY, f64::NAN] {
            assert!(compare(0., z, 1., &[pair(0., 1.)]).is_none())
        }
        assert!(compare(0., 0., 1., &[]).is_none());
        assert!(compare(0., 1., 1., &[pair(0., f64::NAN)]).is_none());
    }
}
