//! Transport a dimensionless, diurnally adjusted change through an irregular station network.
use crate::{Clock, Error, Hour, Variant, MAX_AHEAD, X, Z};
use std::f64::consts::TAU;

const SPEED: [f64; 3] = [12., 24., 48.]; // km per hour
const DIRECTIONS: usize = 12;
const PAST: usize = 12;
const MAX_DELAY: i64 = 16;
const WARM: usize = 14 * 24 + 3;
const MAX_SITES: usize = 2048;

/// A sensor reading, with a UTC receipt hour rounded *up* to its availability boundary.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub valid: Hour,
    pub received: Hour,
    pub celsius: f64,
}

/// One station. Absolute coordinates only enter via peer displacements.
/// A contiguous grid carries explicit missing records. Late readings do not revise earlier answers.
#[derive(Clone, Debug)]
pub struct Trace {
    id: u32,
    clock: Clock,
    first: Hour,
    lag: u8,
    present: Vec<bool>,
    change: Vec<Option<f64>>,
}

impl Trace {
    /// Build immutable features on a fixed-latency grid. A report arriving after its own
    /// nominal deadline is discarded everywhere, even if it could be used subsequently.
    pub fn recorded(id: u32, first: Hour, lag: u8, readings: &[Option<Reading>]) -> Result<Self, Error> {
        Self::from_readings(id, first, lag, readings, Clock::Recorded)
    }

    #[cfg(feature = "research")]
    pub fn nominal(id: u32, first: Hour, lag: u8, values: &[Option<f64>]) -> Result<Self, Error> {
        let mut readings = Vec::with_capacity(values.len());
        for (i, x) in values.iter().enumerate() {
            let valid = first.checked_add(i as i64).ok_or(Error::Clock)?;
            let received = valid.checked_add(i64::from(lag)).ok_or(Error::Clock)?;
            readings.push(x.map(|celsius| Reading {
                valid,
                received,
                celsius,
            }));
        }
        Self::from_readings(id, first, lag, &readings, Clock::Nominal)
    }

    fn from_readings(id: u32, first: Hour, lag: u8, readings: &[Option<Reading>], clock: Clock) -> Result<Self, Error> {
        if !(1..=24).contains(&lag) || readings.is_empty() {
            return Err(Error::Clock);
        }
        let mut rows = Vec::with_capacity(readings.len());
        for (i, &o) in readings.iter().enumerate() {
            let valid = first.checked_add(i as i64).ok_or(Error::Clock)?;
            let deadline = valid.checked_add(i64::from(lag)).ok_or(Error::Clock)?;
            let v = if let Some(x) = o {
                if x.valid != valid || x.received < valid {
                    return Err(Error::Clock);
                }
                if !x.celsius.is_finite() || x.celsius.abs() > 100. {
                    return Err(Error::Value);
                }
                (x.received <= deadline).then_some(x.celsius)
            } else {
                None
            };
            rows.push(v);
        }
        let diff = |i: usize| -> Option<f64> { Some(rows[i]? - rows[i - 3]?) };
        let mut change = vec![None; rows.len()];
        for (i, d) in change.iter_mut().enumerate().skip(WARM) {
            if let Some(now) = diff(i) {
                let mut total = 0.;
                let mut n = 0;
                for j in 1..=14 {
                    if let Some(past) = diff(i - 24 * j) {
                        total += past;
                        n += 1;
                    }
                }
                if n >= 7 {
                    *d = Some(((now - total / f64::from(n)) / 6.).clamp(-1., 1.));
                }
            }
        }
        Ok(Self {
            id,
            clock,
            first,
            lag,
            present: rows.iter().map(Option::is_some).collect(),
            change,
        })
    }

    pub fn id(&self) -> u32 {
        self.id
    }
    pub fn lag(&self) -> u8 {
        self.lag
    }
    fn index(&self, h: Hour, issue: Hour) -> Option<usize> {
        if h.checked_add(i64::from(self.lag))? > issue {
            return None;
        }
        let i = usize::try_from(h.checked_sub(self.first)?).ok()?;
        (i < self.change.len()).then_some(i)
    }
    fn at(&self, h: Hour, issue: Hour) -> Option<f64> {
        self.change[self.index(h, issue)?]
    }
}

/// Location of a source in the target's tangent plane, kilometres east and north.
#[derive(Debug, Clone, Copy)]
pub struct Source<'a> {
    pub trace: &'a Trace,
    pub east: f64,
    pub north: f64,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    source: usize,
    delay: i64,
    weight: f64,
}

#[derive(Debug, Clone)]
struct Ray {
    speed: usize,
    links: Vec<Link>,
}

/// A time-independent set of paths. The target cannot be its own upstream source.
/// The order of the supplied sources does not affect predictions.
#[derive(Debug)]
pub struct Field<'a> {
    target: &'a Trace,
    sources: Vec<Source<'a>>,
    rays: Vec<Ray>,
    variant: Variant,
}

/// Bounded summaries used for both learning and prediction. Never includes a future label.
#[derive(Debug, Clone, Copy)]
pub struct Evidence {
    pub(crate) station: u32,
    pub(crate) clock: Clock,
    pub(crate) variant: Variant,
    pub(crate) issue: Hour,
    pub(crate) valid: Hour,
    pub(crate) x: [f64; X],
    pub(crate) z: [f64; Z],
    active: u16,
}
impl Evidence {
    pub fn station(&self) -> u32 {
        self.station
    }
    pub fn issued(&self) -> Hour {
        self.issue
    }
    pub fn valid(&self) -> Hour {
        self.valid
    }
    pub fn active_paths(&self) -> usize {
        usize::from(self.active)
    }
    pub fn location_features(&self) -> &[f64; X] {
        &self.x
    }
    pub fn spread_features(&self) -> &[f64; Z] {
        &self.z
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Travel {
    signal: f64,
    support: f64,
    count: usize,
}
impl Travel {
    fn shrink(self) -> Option<(f64, f64)> {
        (self.count >= 2).then(|| (self.signal / (1. + self.support), self.support / (1. + self.support)))
    }
}

impl<'a> Field<'a> {
    pub fn new(target: &'a Trace, sources: &[Source<'a>]) -> Result<Self, Error> {
        Self::build(target, sources, Variant::Directed)
    }

    #[cfg(feature = "research")]
    pub fn research(target: &'a Trace, sources: &[Source<'a>], variant: Variant) -> Result<Self, Error> {
        Self::build(target, sources, variant)
    }

    fn build(target: &'a Trace, sources: &[Source<'a>], variant: Variant) -> Result<Self, Error> {
        if target.lag != 1 || sources.len() > MAX_SITES {
            return Err(Error::Station);
        }
        if target.clock == Clock::Recorded && variant != Variant::Directed {
            return Err(Error::Clock);
        }
        let mut sources = sources.to_vec();
        sources.sort_by_key(|s| s.trace.id);
        let mut prev = None;
        let mut bearing = Vec::new();
        let mut distance = Vec::new();
        for s in &sources {
            let d = s.east.hypot(s.north);
            if !d.is_finite() || !(15.0..=200.).contains(&d) || s.trace.id == target.id || Some(s.trace.id) == prev {
                return Err(Error::Station);
            }
            if s.trace.clock != target.clock || s.trace.lag < 2 {
                return Err(Error::Clock);
            }
            prev = Some(s.trace.id);
            bearing.push(s.north.atan2(s.east));
            distance.push(d);
        }
        // Deterministic random ordering of station IDs, a single cycle, so no fixed points.
        if variant == Variant::Permuted && sources.len() >= 2 {
            let mut order: Vec<_> = (0..sources.len()).collect();
            order.sort_by_key(|&i| u64::from(sources[i].trace.id).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let old = bearing.clone();
            for (k, &i) in order.iter().enumerate() {
                bearing[i] = old[order[(k + 1) % order.len()]];
            }
        }

        let mut rays = vec![];
        for (k, v) in SPEED.into_iter().enumerate() {
            for j in 0..DIRECTIONS {
                let angle = (j as f64) * TAU / DIRECTIONS as f64;
                let mut links = vec![];
                for (i, &d) in distance.iter().enumerate() {
                    // angle points *toward the source*, opposite to the incoming velocity.
                    let (along, across) = if variant == Variant::Radial {
                        (d, 0.)
                    } else {
                        let a = bearing[i] - angle;
                        (d * a.cos(), d * a.sin())
                    };
                    let delay = (along / v).round() as i64;
                    if delay <= i64::from(sources[i].trace.lag) || delay > MAX_DELAY {
                        continue;
                    }
                    let weight = (-0.5 * (across / 60.).powi(2)).exp() / (1. + d / 100.);
                    links.push(Link {
                        source: i,
                        delay,
                        weight,
                    });
                }
                if links.len() >= 2 {
                    rays.push(Ray { speed: k, links });
                }
            }
        }
        Ok(Self {
            target,
            sources,
            rays,
            variant,
        })
    }

    /// Missing spatial support is a valid case with zero features. Missing the local
    /// reading one hour before issue means the registered baseline cannot be issued.
    pub fn evidence(&self, issue: Hour, h: u8) -> Result<Evidence, Error> {
        self.compute(issue, h, None)
    }

    /// Fixed field with just one reporting source unavailable, without relearning any parameter.
    pub fn without(&self, issue: Hour, h: u8, source: u32) -> Result<Evidence, Error> {
        if !self.sources.iter().any(|s| s.trace.id == source) {
            return Err(Error::Station);
        }
        self.compute(issue, h, Some(source))
    }

    fn compute(&self, issue: Hour, h: u8, removed: Option<u32>) -> Result<Evidence, Error> {
        if !(1..=MAX_AHEAD).contains(&h) || issue.checked_sub(400).is_none() {
            return Err(Error::Clock);
        }
        let valid = issue.checked_add(i64::from(h)).ok_or(Error::Clock)?;
        if !self
            .target
            .index(issue - 1, issue)
            .is_some_and(|i| self.target.present[i])
        {
            return Err(Error::Missing);
        }
        let mut answer = Evidence {
            station: self.target.id,
            clock: self.target.clock,
            variant: self.variant,
            issue,
            valid,
            x: [0.; X],
            z: [0.; Z],
            active: 0,
        };
        let recent: [Option<f64>; PAST] = std::array::from_fn(|i| self.target.at(issue - i as i64 - 1, issue));
        let past_weight: [f64; PAST] = std::array::from_fn(|i| (-0.25 * i as f64).exp2());
        let shift = if self.variant == Variant::Old { 14 * 24 } else { 0 };
        let mut mass = [1.; 3]; // a no-propagation hypothesis at every speed
        let mut moment2 = [0.; 3];
        for ray in &self.rays {
            let mut aligned = [Travel::default(); PAST + 1];
            for link in &ray.links {
                let source = self.sources[link.source].trace;
                if Some(source.id) == removed || link.delay < i64::from(h) + i64::from(source.lag) {
                    continue;
                }
                let delay = link.delay + shift;
                for (j, sum) in aligned.iter_mut().enumerate() {
                    let target_time = if j == 0 { valid } else { issue - j as i64 };
                    if let Some(x) = source.at(target_time - delay, issue) {
                        sum.count += 1;
                        sum.support += link.weight;
                        sum.signal += link.weight * x;
                    }
                }
            }
            let Some((future, support)) = aligned[0].shrink() else {
                continue;
            };
            let mut gain = 0.;
            let mut n = 1.;
            for i in 0..PAST {
                if let (Some(y), Some((p, _))) = (recent[i], aligned[i + 1].shrink()) {
                    gain += past_weight[i] * p * (2. * y - p);
                    n += past_weight[i];
                }
            }
            let tilt = (gain / n).clamp(-0.5, 0.5);
            let weight = (6. * tilt).exp();
            let trust = (2. * tilt).max(0.);
            let delta = aligned[1].shrink().map_or(0., |(x, _)| 0.5 * (future - x));
            let contrast = recent[0].map_or(0., |y| 0.5 * (future - support * y));
            let x = [
                future.min(0.),
                future.max(0.),
                delta,
                contrast,
                future * f64::from(h - 1) / 5.,
                future * trust,
            ];
            let z = [future.abs(), future * future, delta.abs(), contrast.abs()];
            let k = ray.speed;
            answer.active += 1;
            mass[k] += weight;
            moment2[k] += weight * future;
            for (i, &u) in x.iter().enumerate() {
                answer.x[k * 6 + i] += weight * u;
            }
            for (i, &u) in z.iter().enumerate() {
                answer.z[k * 4 + i] += weight * u;
            }
        }
        for k in 0..SPEED.len() {
            for x in &mut answer.x[k * 6..][..6] {
                *x /= mass[k];
            }
            for z in &mut answer.z[k * 4..][..4] {
                *z /= mass[k];
            }
            let v = &mut answer.z[k * 4 + 1];
            *v = (*v - (moment2[k] / mass[k]).powi(2)).max(0.).sqrt();
        }
        if !answer.x.iter().all(|x| x.abs() <= 1.) || !answer.z.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err(Error::Numerical);
        }
        Ok(answer)
    }
}
