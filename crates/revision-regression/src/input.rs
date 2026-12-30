use crate::{Error, Hour};
use std::collections::BTreeMap;

/// Only recorded evidence is available without enabling the research feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Clock {
    Recorded,
    #[cfg(feature = "research")]
    Nominal,
}

/// The caller defines a stable schema ID for the units, ordering and transformations.
/// A changed feature definition must receive a new schema ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub schema: u64,
    pub current: usize,
    pub revision: usize,
    pub horizon: u16,
    pub clock: Clock,
}
impl Layout {
    pub(crate) fn validate(self) -> Result<(), Error> {
        if self.schema == 0
            || !(1..=96).contains(&self.current)
            || !(1..=96).contains(&self.revision)
            || self.horizon == 0
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    pub(crate) fn matches(self, other: Layout) -> Result<(), Error> {
        if self.clock != other.clock {
            Err(Error::MixedClocks)
        } else if self != other {
            Err(Error::Shape)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub station: u32,
    pub group: u32,
    pub issue: Hour,
    pub target: Hour,
}

/// A forecast in physical units. Scale is positive and refers to a standard deviation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub mean: f64,
    pub scale: f64,
}
impl Estimate {
    pub(crate) fn validate(self) -> Result<(), Error> {
        if !(-150.0..=150.0).contains(&self.mean) || !self.scale.is_finite() || self.scale <= 0. || self.scale > 100. {
            return Err(Error::Bounds);
        }
        Ok(())
    }
}

/// All features and the reference estimate must have been available by issue.
/// For generic inputs the caller attests to these timestamps. The weather adapter
/// validates the individual constituent timestamps as well.
#[derive(Debug, Clone)]
pub struct Case {
    pub(crate) layout: Layout,
    pub(crate) key: Key,
    pub(crate) base: Estimate,
    pub(crate) inputs: Vec<f64>,
}
impl Case {
    pub fn new(
        layout: Layout,
        key: Key,
        latest_arrival: Hour,
        base: Estimate,
        current: &[f64],
        revision: &[f64],
    ) -> Result<Self, Error> {
        layout.validate()?;
        if key.issue.checked_add(i64::from(layout.horizon)) != Some(key.target) {
            return Err(Error::Key);
        }
        if latest_arrival > key.issue {
            return Err(Error::Timing);
        }
        if current.len() != layout.current || revision.len() != layout.revision {
            return Err(Error::Shape);
        }
        if !current.iter().chain(revision).all(|x| (-1.0..=1.0).contains(x)) {
            return Err(Error::Bounds);
        }
        base.validate()?;
        let mut inputs = Vec::with_capacity(current.len() + revision.len());
        inputs.extend_from_slice(current);
        inputs.extend_from_slice(revision);
        Ok(Self {
            layout,
            key,
            base,
            inputs,
        })
    }

    pub fn key(&self) -> Key {
        self.key
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn reference(&self) -> Estimate {
        self.base
    }
    pub fn features(&self) -> (&[f64], &[f64]) {
        self.inputs.split_at(self.layout.current)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Label {
    pub station: u32,
    pub target: Hour,
    pub received: Hour,
    pub value: f64,
    pub clock: Clock,
}

#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub(crate) site: usize,
    pub(crate) response: f64,
    pub(crate) scale: f64,
}
pub(crate) struct Site {
    pub(crate) group: u32,
    pub(crate) rows: usize,
    last: Hour,
}

/// One training set for one forecast horizon, with an upper-exclusive cutoff.
/// Insertion rejects a late label *before* changing any training statistics.
pub struct Dataset {
    pub(crate) layout: Layout,
    pub(crate) stop: Hour,
    pub(crate) inputs: Vec<f64>,
    pub(crate) rows: Vec<Row>,
    pub(crate) sites: Vec<Site>,
    by_station: BTreeMap<u32, usize>,
}
impl Dataset {
    pub fn new(layout: Layout, stop: Hour) -> Result<Self, Error> {
        layout.validate()?;
        Ok(Self {
            layout,
            stop,
            inputs: vec![],
            rows: vec![],
            sites: vec![],
            by_station: BTreeMap::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn reserve(&mut self, count: usize) -> Result<(), Error> {
        let features = count
            .checked_mul(self.layout.current + self.layout.revision)
            .ok_or(Error::Shape)?;
        self.inputs.try_reserve_exact(features).map_err(|_| Error::Shape)?;
        self.rows.try_reserve_exact(count).map_err(|_| Error::Shape)
    }
    pub fn push(&mut self, case: &Case, label: Label) -> Result<(), Error> {
        self.layout.matches(case.layout)?;
        let k = case.key;
        if label.clock != self.layout.clock {
            return Err(Error::MixedClocks);
        }
        if label.station != k.station || label.target != k.target {
            return Err(Error::Key);
        }
        if label.received < k.target || label.received >= self.stop {
            return Err(Error::Timing);
        }
        if !(-150.0..=150.0).contains(&label.value) {
            return Err(Error::Bounds);
        }
        let site = if let Some(&i) = self.by_station.get(&k.station) {
            let s = &mut self.sites[i];
            if s.group != k.group {
                return Err(Error::Key);
            }
            if s.last >= k.target {
                return Err(Error::Duplicate);
            }
            s.rows += 1;
            s.last = k.target;
            i
        } else {
            let i = self.sites.len();
            self.by_station.insert(k.station, i);
            self.sites.push(Site {
                group: k.group,
                rows: 1,
                last: k.target,
            });
            i
        };
        let response = (label.value - case.base.mean).clamp(-6., 6.);
        self.inputs.extend_from_slice(&case.inputs);
        self.rows.push(Row {
            site,
            response,
            scale: case.base.scale,
        });
        Ok(())
    }
}
