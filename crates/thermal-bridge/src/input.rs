use crate::{
    basis::{features, Basis, Geometry, Variant},
    Error, Hour, FIRST_GAP, HISTORY, LAST_GAP,
};

/// Clock evidence never upgrades automatically. The caller owns evidence for recorded timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Clock {
    Recorded,
    #[cfg(feature = "research")]
    Nominal,
}

/// A version of a forecast. Once computed, past anchor versions must be archived unmodified.
#[derive(Debug, Clone, Copy)]
pub struct Guide {
    pub station: u32,
    pub valid: Hour,
    pub made: Hour,
    pub received: Hour,
    pub celsius: f64,
    pub scale: f64,
}
/// Actual valid hour and actual availability of a thermometer reading.
#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub station: u32,
    pub valid: Hour,
    pub received: Hour,
    pub celsius: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Slot {
    pub guide: Guide,
    pub report: Option<Observation>,
}

/// One issuance. History is newest first, exactly one slot per hour. An unknown report is None.
/// The two target guides are the earlier hour (target minus two) and the target itself.
#[derive(Debug, Clone)]
pub struct Input {
    pub issued: Hour,
    pub history: [Slot; HISTORY],
    pub target: Guide,
    pub two_hours_before: Guide,
    pub solar_hour_at_report: u8,
}

pub(crate) fn temperature(v: f64) -> Result<(), Error> {
    if !(-100.0..=80.).contains(&v) {
        return Err(Error::NonFiniteOrOutOfRange);
    }
    Ok(())
}
impl Guide {
    fn check(&self, id: u32, valid: Hour, issued: Hour) -> Result<(), Error> {
        if self.station != id || self.valid != valid {
            return Err(Error::BadKey);
        }
        if self.made > self.received || self.made >= self.valid {
            return Err(Error::BadClock);
        }
        if self.received > issued || self.received >= self.valid {
            return Err(Error::ForecastTooLate);
        }
        if !(self.scale.is_finite() && self.scale > 0. && self.scale <= 50.) {
            return Err(Error::NonFiniteOrOutOfRange);
        }
        temperature(self.celsius)
    }
}
impl Observation {
    fn check(&self, id: u32, valid: Hour) -> Result<(), Error> {
        if self.station != id || self.valid != valid {
            return Err(Error::BadKey);
        }
        if self.received < self.valid {
            return Err(Error::BadClock);
        }
        temperature(self.celsius)
    }
}

#[derive(Debug, Clone)]
pub struct Case {
    pub(crate) station: u32,
    pub(crate) issued: Hour,
    pub(crate) valid: Hour,
    pub(crate) gap: u8,
    pub(crate) clock: Clock,
    pub(crate) variant: Variant,
    pub(crate) anchor: f64,
    pub(crate) basis: Basis,
    pub(crate) scale_clamped: bool,
    geometry: Geometry,
}

#[derive(Debug, Clone)]
pub struct Sample {
    pub(crate) case: Case,
    pub(crate) received: Hour,
    pub(crate) truth: f64,
}

impl Input {
    fn check(&self) -> Result<u8, Error> {
        let g = self.target;
        let last = self.history[0].guide.valid;
        if !(last <= self.issued && self.issued < g.valid) {
            return Err(Error::BadClock);
        }
        if self.solar_hour_at_report >= 24 {
            return Err(Error::NonFiniteOrOutOfRange);
        }
        let d = g
            .valid
            .checked_sub(last)
            .and_then(|n| u8::try_from(n).ok())
            .ok_or(Error::BadClock)?;
        if !(FIRST_GAP..=LAST_GAP).contains(&d) {
            return Err(Error::WrongGap);
        }
        g.check(g.station, g.valid, self.issued)?;
        self.two_hours_before
            .check(g.station, g.valid.checked_sub(2).ok_or(Error::BadClock)?, self.issued)?;
        if self.history[0].report.is_none() {
            return Err(Error::LastReportAbsent);
        }
        for (i, slot) in self.history.iter().enumerate() {
            let valid = last.checked_sub(i as Hour).ok_or(Error::BadClock)?;
            slot.guide.check(g.station, valid, self.issued)?;
            if let Some(o) = slot.report {
                o.check(g.station, valid)?;
                if o.received > self.issued {
                    return Err(Error::LateReport);
                }
            }
        }
        // A slope ending two hours after the report must reuse the identical anchor in its first term.
        if d == 2 {
            let a = self.two_hours_before;
            let b = self.history[0].guide;
            if (a.made, a.received, a.celsius, a.scale) != (b.made, b.received, b.celsius, b.scale) {
                return Err(Error::BadKey);
            }
        }
        Ok(d)
    }
    /// Apply the strict recorded time contract.
    pub fn recorded(&self) -> Result<Case, Error> {
        self.form(Clock::Recorded, Variant::Full, None)
    }
    #[cfg(feature = "research")]
    pub fn nominal(&self, variant: Variant, control: Option<[f64; 9]>) -> Result<Case, Error> {
        self.form(Clock::Nominal, variant, control)
    }
    fn form(&self, clock: Clock, variant: Variant, control: Option<[f64; 9]>) -> Result<Case, Error> {
        let gap = self.check()?;
        let target = self.target;
        let (basis, geometry) = features(self, gap, variant, control)?;
        if !basis.valid() {
            return Err(Error::NumericalFailure);
        }
        Ok(Case {
            station: target.station,
            issued: self.issued,
            valid: target.valid,
            gap,
            clock,
            variant,
            anchor: target.celsius,
            basis,
            geometry,
            scale_clamped: !(0.25..=4.).contains(&target.scale)
                || self
                    .history
                    .iter()
                    .take(8)
                    .any(|h| !(0.25..=4.).contains(&h.guide.scale)),
        })
    }
}
impl Case {
    pub fn gap(&self) -> u8 {
        self.gap
    }
    pub fn valid(&self) -> Hour {
        self.valid
    }
    pub fn anchor(&self) -> f64 {
        self.anchor
    }
    pub fn geometry(&self) -> Geometry {
        self.geometry
    }
    /// The receipt time of this outcome is checked again by Model::fit against its cutoff.
    pub fn label(self, truth: Observation) -> Result<Sample, Error> {
        truth.check(self.station, self.valid)?;
        Ok(Sample {
            case: self,
            received: truth.received,
            truth: truth.celsius,
        })
    }
}
