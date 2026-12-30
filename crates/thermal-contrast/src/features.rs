//! Independent thermal and dew-point axes. All coordinates are bounded.
//! A source retains the same identity when another goes missing.
use super::{Case, Inputs, PROVIDERS};
const COMMON: usize = 16;
const INDIVIDUAL: usize = 6;
pub(crate) const DIM: usize = COMMON + INDIVIDUAL * PROVIDERS;
pub(crate) type Row = [f64; DIM];

#[inline]
fn squash(x: f64) -> f64 {
    x / (1. + x.abs())
}

impl Case {
    /// Excluding one member recomputes ALL consensus coordinates, keeping the anchor fixed.
    pub(crate) fn row(&self, inputs: Inputs) -> Row {
        let mut x = [0.; DIM];
        let mut t = [0.; PROVIDERS];
        let mut d = [0.; PROVIDERS];
        let mut sum = [0.; 6];
        let mut n = 0.;
        let paired = inputs == Inputs::Paired;
        for (i, p) in self.corrected.iter().enumerate() {
            let Some(p) = p else { continue };
            t[i] = p.raw.t - p.slow[0];
            d[i] = if paired { p.raw.d - p.slow[1] } else { 0. };
            let values = [
                t[i],
                d[i],
                p.slow[0],
                p.slow[1],
                p.fast[0] - p.slow[0],
                p.fast[1] - p.slow[1],
            ];
            for (s, v) in sum.iter_mut().zip(values) {
                *s += v;
            }
            n += 1.;
        }
        if n < 3. {
            return x;
        }
        let [mean_t, mean_d, slow_t, slow_d, fast_t, fast_d] = sum.map(|v| v / n);
        let gap = if paired {
            squash((mean_t - mean_d - 5.) / 5.)
        } else {
            0.
        };
        let delta = squash(mean_t - self.anchor);
        let recent_t = squash(fast_t);
        let recent_d = if paired { squash(fast_d) } else { 0. };
        let (mut spread, mut moisture, mut association, mut third) = (0., 0., 0., 0.);
        for (i, p) in self.corrected.iter().enumerate() {
            let Some(p) = p else { continue };
            let u = squash(t[i] - mean_t);
            let v = squash(d[i] - mean_d);
            spread += u * u / n;
            moisture += v * v / n;
            association += u * v / n;
            third += u * u * u / n;
            let offset = COMMON + INDIVIDUAL * i;
            let coupled = (u + v) * 0.5;
            let contrast = (u - v) * 0.5;
            // Learn different responses to co-movement, change in deficit, and an unusual
            // relationship between those two. No claim about fluxes follows from a contrast.
            let thermal = squash(p.fast[0] - p.slow[0] - fast_t);
            let humid = if paired {
                squash(p.fast[1] - p.slow[1] - fast_d)
            } else {
                0.
            };
            x[offset..offset + INDIVIDUAL].copy_from_slice(&[coupled, contrast, u * v, v * gap, thermal, humid]);
        }
        x[..COMMON].copy_from_slice(&[
            1.,
            delta,
            squash(mean_t + slow_t - self.anchor),
            squash(slow_t),
            recent_t,
            squash((mean_t - 15.) / 15.),
            spread,
            third,
            gap,
            if paired { squash(slow_d) } else { 0. },
            recent_d,
            moisture,
            association,
            gap * delta,
            gap * recent_t,
            gap * recent_d,
        ]);
        x
    }
}
