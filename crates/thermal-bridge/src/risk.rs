//! Fixed-anchor diagnostics and analytic gradients of the training objective.
use crate::{input::temperature, Error};

const INV_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI / 2.;
const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// Two-sided symmetric approximation of the normal CDF, using the density once.
/// Abramowitz & Stegun 26.2.17. Its error is measured against an independent implementation.
fn normal(z: f64) -> (f64, f64) {
    let density = INV_SQRT_2PI * (-0.5 * z * z).exp();
    let t = 1. / (1. + 0.2316419 * z.abs());
    let tail =
        density * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let cdf = if z == 0. {
        0.5
    } else if z > 0. {
        1. - tail
    } else {
        tail
    };
    (cdf, density)
}

fn terms(e: f64, s: f64) -> (f64, f64, f64) {
    let (p, phi) = normal(e / s);
    let g = 2. * p - 1.;
    let h = 2. * phi - INV_SQRT_PI;
    (e * g + s * h, g, h)
}

pub(crate) fn loss(e: f64, s: f64) -> (f64, f64, f64) {
    let (score, g, h) = terms(e, s);
    let m = (e * e + 0.01).sqrt();
    (
        0.60 * score + 0.30 * (m - 0.1) + 0.05 * e * e,
        0.60 * g + 0.30 * e / m + 0.10 * e,
        0.60 * h,
    )
}

fn check(location: f64, s: f64, truth: f64) -> Result<(), Error> {
    temperature(truth)?;
    if !location.is_finite() || location.abs() > 120. || s <= 0. || !s.is_finite() || s > 100. {
        return Err(Error::NonFiniteOrOutOfRange);
    }
    Ok(())
}

/// Continuous ranked probability score of a Gaussian. Smaller values indicate lower loss.
pub fn gaussian_crps(location: f64, s: f64, truth: f64) -> Result<f64, Error> {
    check(location, s, truth)?;
    Ok(terms(location - truth, s).0)
}

/// Dimensionless CRPS per degree Celsius plus the mean of the Brier scores for the
/// events that the *original, common* forecast required a correction above +1 or below -1 °C.
/// The anchor must be fixed before the candidate is known.
pub fn correction_score(anchor: f64, location: f64, s: f64, truth: f64) -> Result<f64, Error> {
    temperature(anchor)?;
    let base = gaussian_crps(location, s, truth)?;
    let low = normal((anchor - 1. - location) / s).0;
    let high = normal((location - anchor - 1.) / s).0;
    let outcome = |b| f64::from(u8::from(b));
    Ok(base + 0.5 * ((low - outcome(truth < anchor - 1.)).powi(2) + (high - outcome(truth > anchor + 1.)).powi(2)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signs_and_values_match_known_scores() {
        assert!((gaussian_crps(0., 1., 0.).unwrap() - 0.233694977255109).abs() < 1e-13);
        assert!((gaussian_crps(1., 1., 0.).unwrap() - 0.602441357627616).abs() < 2e-7);
        assert!(gaussian_crps(1., 0., 0.).is_err());
        assert!(correction_score(f64::NAN, 0., 1., 1.).is_err());
        assert!(correction_score(0., 0., 1., 0.).unwrap() < correction_score(0., 0., 1., 2.).unwrap());
    }
    #[test]
    fn objective_derivatives_match_differences() {
        for e in [-7., -1., -0.1, 0., 0.4, 2., 8.] {
            for s in [0.15, 0.7, 1.4, 3.] {
                let h = 1e-5;
                let (_, a, b) = loss(e, s);
                let da = (loss(e + h, s).0 - loss(e - h, s).0) / (2. * h);
                let db = (loss(e, s + h).0 - loss(e, s - h).0) / (2. * h);
                assert!(
                    (a - da).abs() < 3e-5 && (b - db).abs() < 3e-5,
                    "{e} {s} {a} {da} {b} {db}"
                );
            }
        }
    }
}
