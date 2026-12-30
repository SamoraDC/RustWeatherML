//! Split calibration in physical units. No independence or distributional guarantee is assumed.
use super::{Error, Estimate, Hour, Mode, Report};

#[derive(Debug, Clone, Copy)]
pub struct Verification {
    pub estimate: Estimate,
    pub report: Report,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lower: f64,
    pub upper: f64,
}
impl Interval {
    /// Central interval score at an excluded probability alpha.
    pub fn score(&self, truth: f64, alpha: f64) -> Result<f64, Error> {
        if !(alpha > 0.
            && alpha < 1.
            && truth.is_finite()
            && self.lower.is_finite()
            && self.upper.is_finite()
            && self.lower <= self.upper)
        {
            return Err(Error::InvalidParameters);
        }
        Ok(self.upper - self.lower + 2. / alpha * ((self.lower - truth).max(0.) + (truth - self.upper).max(0.)))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Bands {
    through: Hour,
    trained: Hour,
    identity: u64,
    lead: u8,
    mode: Mode,
    sigma: f64,
    radius: [f64; 2],
}
impl Bands {
    /// Estimate spread from a disjoint sequence of verified forecasts.
    pub fn fit(pairs: &[Verification], through: Hour) -> Result<Self, Error> {
        if pairs.len() < 40 {
            return Err(Error::InadequateSample);
        }
        let first = pairs[0].estimate;
        let trained = first.through;
        let lead = first.stamp.lead()?;
        let mode = first.mode;
        let mut errors = Vec::new();
        let mut keys = std::collections::BTreeSet::new();
        for Verification { estimate, report } in pairs {
            report.check(estimate.stamp, through)?;
            if !keys.insert((report.station, report.valid)) {
                return Err(Error::RepeatedReport);
            }
            if estimate.stamp.lead()? != lead || estimate.through != trained || estimate.identity != first.identity {
                return Err(Error::MismatchedKey);
            }
            if estimate.mode != mode {
                return Err(Error::MixedClocks);
            }
            errors.push((estimate.temperature() - report.temperature).abs());
        }
        let sigma = errors.iter().sum::<f64>() / errors.len() as f64 * std::f64::consts::FRAC_PI_2.sqrt();
        errors.sort_unstable_by(f64::total_cmp);
        let quantile = |pct: usize| errors[(pct * errors.len()).div_ceil(100) - 1];
        let radius = [quantile(80), quantile(95)];
        if !sigma.is_finite() || sigma <= 0. || radius[0] <= 0. {
            return Err(Error::InadequateSample);
        }
        Ok(Self {
            through,
            trained,
            identity: first.identity,
            lead,
            mode,
            sigma,
            radius,
        })
    }
    pub fn sigma(self) -> f64 {
        self.sigma
    }
    pub fn radii(self) -> [f64; 2] {
        self.radius
    }
    /// Central 80% and 95% intervals.
    pub fn intervals(&self, estimate: Estimate) -> Result<[Interval; 2], Error> {
        if estimate.stamp.issued <= self.through {
            return Err(Error::FutureFit);
        }
        if estimate.mode != self.mode {
            return Err(Error::MixedClocks);
        }
        if estimate.stamp.lead()? != self.lead || estimate.through != self.trained || estimate.identity != self.identity
        {
            return Err(Error::MismatchedKey);
        }
        let mean = estimate.temperature();
        Ok(self.radius.map(|d| Interval {
            lower: mean - d,
            upper: mean + d,
        }))
    }
}
