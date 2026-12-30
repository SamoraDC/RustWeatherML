//! Six fixed providers at three forecast ages. Wind is in m/s,
//! direction in meteorological degrees, shortwave in W/m², pressure in hPa.
//! Temperature is Celsius. A missing block returns no update. The reference
//! on valid slots never changes because an additional provider appeared.
use crate::{Case, Clock, Error, Estimate, Hour, Key, Layout};
use std::f64::consts::TAU;
pub const VARIABLES: usize = 31;
pub const CHANGES: usize = 31;
pub const MEMBERS: usize = 6;

#[derive(Debug, Clone, Copy)]
pub struct Fields {
    pub degrees: [f64; MEMBERS],
    pub dew: f64,
    pub cloud_percent: f64,
    pub speed: f64,
    pub from_degrees: f64,
    pub gust: f64,
    pub pressure: f64,
    pub shortwave: f64,
}
impl Fields {
    fn check(self) -> Result<(), Error> {
        let allowed = self.degrees.iter().all(|v| (-100.0..=80.0).contains(v))
            && (-120.0..=80.0).contains(&self.dew)
            && (0.0..=100.0).contains(&self.cloud_percent)
            && (0.0..=150.0).contains(&self.speed)
            && (0.0..=360.0).contains(&self.from_degrees)
            && (0.0..=170.0).contains(&self.gust)
            && (800.0..=1150.0).contains(&self.pressure)
            && (0.0..=1800.0).contains(&self.shortwave);
        if allowed {
            Ok(())
        } else {
            Err(Error::Bounds)
        }
    }
    pub fn consensus(self) -> f64 {
        self.degrees.iter().sum::<f64>() / MEMBERS as f64
    }
    fn spread(self) -> f64 {
        let m = self.consensus();
        (self.degrees.iter().map(|v| (v - m).powi(2)).sum::<f64>() / MEMBERS as f64).sqrt()
    }
    fn wind(self) -> (f64, f64) {
        let (s, c) = self.from_degrees.to_radians().sin_cos();
        (-self.speed * s, -self.speed * c)
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Cycle {
    pub station: u32,
    pub target: Hour,
    pub age_days: u8,
    /// The latest initialization and latest receipt of all required fields.
    pub initialized: Hour,
    pub received: Hour,
    pub clock: Clock,
    pub fields: Fields,
}
#[derive(Debug, Clone, Copy)]
pub struct Report {
    pub station: u32,
    pub valid: Hour,
    pub received: Hour,
    pub clock: Clock,
    pub degrees: f64,
}

/// Read immutable editions by target and forecast age. Use a separate instance per station.
/// A caller is responsible for providing the correct source identities and units.
pub trait Archive {
    fn cycle(&self, target: Hour, age_days: u8) -> Option<Cycle>;
    fn thermometer(&self, valid: Hour, as_of: Hour) -> Option<Report>;
}

#[derive(Debug, Clone, Copy)]
pub struct Station {
    pub station: u32,
    pub group: u32,
    pub longitude: f64,
    pub clock: Clock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Map {
    Full,
    #[cfg(feature = "research")]
    WithoutFirstRevision,
}

impl Map {
    pub fn layout(self, clock: Clock, days: u8) -> Result<Layout, Error> {
        if !(1..=3).contains(&days) {
            return Err(Error::Key);
        }
        let schema = match self {
            Self::Full => 0x7257_0001,
            #[cfg(feature = "research")]
            Self::WithoutFirstRevision => 0x7257_0002,
        };
        Ok(Layout {
            schema,
            current: VARIABLES,
            revision: CHANGES,
            horizon: u16::from(days) * 24,
            clock,
        })
    }
    fn first(self) -> usize {
        match self {
            Self::Full => 0,
            #[cfg(feature = "research")]
            Self::WithoutFirstRevision => 1,
        }
    }
}

fn bound(x: f64) -> f64 {
    x.clamp(-1., 1.)
}
fn summary(a: Fields, b: Fields, first: usize) -> (f64, f64, f64, f64) {
    let count = (MEMBERS - first) as f64;
    let changes = || a.degrees[first..].iter().zip(&b.degrees[first..]).map(|(x, y)| x - y);
    let m = changes().sum::<f64>() / count;
    let sd = (changes().map(|x| (x - m).powi(2)).sum::<f64>() / count).sqrt();
    (
        m,
        sd,
        changes().map(f64::abs).sum::<f64>() / count,
        changes().map(|v| if v == 0. { 0. } else { v.signum() }).sum::<f64>() / count,
    )
}

impl Station {
    fn fetch(self, archive: &impl Archive, target: Hour, days: u8, issue: Hour) -> Result<Option<Fields>, Error> {
        let Some(v) = archive.cycle(target, days) else {
            return Ok(None);
        };
        if v.station != self.station || v.target != target || v.age_days != days {
            return Err(Error::Key);
        }
        if v.clock != self.clock {
            return Err(Error::MixedClocks);
        }
        let deadline = target.checked_sub(24 * i64::from(days)).ok_or(Error::Timing)?;
        // A provider may have used an earlier run within its age bin. Never use
        // a forecast received after the nominal cutoff of a historical slot.
        if v.initialized > v.received
            || v.received > deadline
            || deadline > issue
            || v.initialized <= deadline.checked_sub(24).ok_or(Error::Timing)?
        {
            return Err(Error::Timing);
        }
        v.fields.check()?;
        Ok(Some(v.fields))
    }

    /// Construct a row from only legally aged vintages. Past report holes carry
    /// no response weight. Three pseudo-observations keep the scale positive.
    pub fn case(self, archive: &impl Archive, target: Hour, days: u8, map: Map) -> Result<Option<Case>, Error> {
        let layout = map.layout(self.clock, days)?;
        if !(-180.0..=180.0).contains(&self.longitude) {
            return Err(Error::Bounds);
        }
        let issue = target.checked_sub(24 * i64::from(days)).ok_or(Error::Timing)?;
        if issue.checked_sub(24 * 30).is_none() {
            return Err(Error::Timing);
        }
        macro_rules! required {
            ($t:expr,$d:expr) => {
                match self.fetch(archive, $t, $d, issue)? {
                    Some(v) => v,
                    None => return Ok(None),
                }
            };
        }
        let a = required!(target, days);
        let a3 = required!(target - 3, days);
        let a24 = required!(target - 24, days);
        let h = days.min(2);
        let t = target - 24 * i64::from(days - h);
        let (k, u) = if days == 1 { (2, target) } else { (1, issue + 24) };
        let primary = (required!(t, h), required!(t, h + 1));
        let second = (required!(u, k), required!(u, k + 1));
        let previous = (required!(t - 24, h), required!(t - 24, h + 1));
        let (mut sum, mut sq, mut n) = (0., 3. * 1.5 * 1.5, 3.);
        for age in 1..=28 {
            let prior = issue - 24 * age;
            let Some(obs) = archive.thermometer(prior, issue) else {
                continue;
            };
            if obs.station != self.station || obs.valid != prior {
                return Err(Error::Key);
            }
            if obs.clock != self.clock {
                return Err(Error::MixedClocks);
            }
            if obs.received > issue || obs.received < prior {
                return Err(Error::Timing);
            }
            if !(-100.0..=80.0).contains(&obs.degrees) {
                return Err(Error::Bounds);
            }
            let Some(f) = self.fetch(archive, prior, days, issue)? else {
                continue;
            };
            let e = (obs.degrees - f.consensus()).clamp(-6., 6.);
            sum += e;
            sq += e * e;
            n += 1.;
        }
        let bias = sum / n;
        let scale = (sq / n - bias * bias).max(0.).sqrt().clamp(0.25, 4.);
        let mean = a.consensus();
        let spread = a.spread();
        let base = Estimate {
            mean: mean + bias,
            scale,
        };
        let (hour_sin, hour_cos) = (TAU * (target.rem_euclid(24) as f64 / 24. + self.longitude / 360.)).sin_cos();
        let (year_sin, year_cos) = (TAU * target as f64 / (365.2425 * 24.)).sin_cos();
        let (east, north) = a.wind();
        let light = bound(a.shortwave / 800.);
        let cloud = a.cloud_percent / 100.;
        let speed = bound(a.speed / 10.);
        let swing = bound((mean - a3.consensus()) / 6.);
        let mut x = vec![
            1.,
            hour_sin,
            hour_cos,
            year_sin,
            year_cos,
            bound((mean - 15.) / 25.),
            bound(spread / 3.),
        ];
        x.extend(a.degrees.map(|v| bound((v - mean) / 3.)));
        x.extend([
            bound((mean - a.dew) / 20.),
            cloud,
            bound(east / 12.),
            bound(north / 12.),
            bound(a.gust / 20.),
            bound((a.pressure - 1013.) / 30.),
            light,
            speed,
            swing,
            bound((mean - a24.consensus()) / 8.),
            bound((a.pressure - a24.pressure) / 12.),
            (a.cloud_percent - a24.cloud_percent) / 100.,
            bound((a.speed - a24.speed) / 8.),
            bias / 6.,
            scale / 4.,
            light * (1. - cloud),
            speed * cloud * (1. - light),
            bound(spread / 3.) * speed,
        ]);
        let (fresh, old) = primary;
        let (m, d, absolute, sign) = summary(fresh, old, map.first());
        let (link, _, _, _) = summary(second.0, second.1, map.first());
        let (last, _, _, _) = summary(previous.0, previous.1, map.first());
        let (u0, v0) = fresh.wind();
        let (u1, v1) = old.wind();
        let moisture = fresh.dew - old.dew;
        let radiation = bound((fresh.shortwave - old.shortwave) / 500.);
        let motion = bound(m / 2.);
        let mut r: Vec<_> = (0..MEMBERS)
            .map(|j| {
                if j < map.first() {
                    0.
                } else {
                    bound((fresh.degrees[j] - old.degrees[j]) / 4.)
                }
            })
            .collect();
        r.extend([
            motion,
            bound(d / 2.),
            bound(m.abs() / 2.),
            bound(absolute / 2.),
            bound(m / (1. + d)),
            sign,
            bound(moisture / 4.),
            (fresh.cloud_percent - old.cloud_percent) / 100.,
            bound((u0 - u1) / 6.),
            bound((v0 - v1) / 6.),
            bound((fresh.gust - old.gust) / 8.),
            bound((fresh.pressure - old.pressure) / 8.),
            radiation,
            motion * light,
            motion * speed,
            motion * cloud,
            motion * swing,
            bound((m - moisture) / 3.),
            radiation * (1. - cloud),
            bound(link / 2.),
            bound(link.abs() / 2.),
            bound(last / 2.),
            bound(last.abs() / 2.),
            bound((m - link) / 4.),
            bound((m - last) / 4.),
        ]);
        let key = Key {
            station: self.station,
            group: self.group,
            issue,
            target,
        };
        Case::new(layout, key, issue, base, &x, &r).map(Some)
    }
}
