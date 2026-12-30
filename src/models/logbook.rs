//! The second memory of a station: its past errors, looked up by weather.
//!
//! The first one, [`super::apprentice::Memory`], fades with time and knows a few directions. A habit that none of them
//! describes, such as what a certain wind does at this station, is worth remembering when that weather returns. So for
//! every hour ahead the station looks up the past hours whose forecasts were most alike and asks how they went wrong.
//! The answer is the one of a Gaussian process: the errors of two hours have `worth · likeness · 2^(-days apart /
//! half-life)` in common, and the rest of each error is noise.

use super::{
    linear::{at, checked_solve, dot, SolveFailure, SolveReport},
    numeric::exp,
};
use crate::{clock::Hour, data::LEADS};
use serde::{Deserialize, Serialize};
use std::{
    array::from_fn,
    iter::successors,
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

static ABSTENTIONS: AtomicU64 = AtomicU64::new(0);
/// Number of invalid solves in this process. A candidate with a nonzero count fails validation.
pub fn abstentions() -> u64 {
    ABSTENTIONS.load(Ordering::Relaxed)
}

#[derive(Debug, Clone)]
pub struct Weights {
    pub selected: Vec<(usize, f64)>,
    pub diagnostic: SolveReport,
}

/// Days that can be looked up, counted from the hour of interest.
pub const DAYS: usize = 150;
/// Past hours that have a say in one answer.
pub const TWINS: usize = 64;
/// The weather and the errors are stored in steps of 1/25 standard deviation.
const STEPS: f32 = 25.0;
/// An error that is not known.
const UNKNOWN: i8 = i8::MIN;
/// An error has the say of at most this many spreads.
const LOUDEST: f32 = 3.0;

/// What makes two hours alike. Learned once from the errors of many stations, the same for all of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Likeness {
    /// How far apart one standard deviation of each input puts two hours. Zero for inputs that do not matter.
    pub weight: Vec<f32>,
    /// Variance of the errors that comes back with the weather, and the rest of it, both in squared spreads.
    pub worth: f64,
    pub noise: f64,
    /// Days after which a past error has half of its say.
    pub half_life: f64,
}

impl Likeness {
    /// The weather of an hour, from the inputs of the networks in standard deviations.
    pub fn place(&self, scaled: &[f32]) -> Vec<i8> {
        let matter = scaled.iter().zip(&self.weight).filter(|(_, w)| **w > 0.0);
        matter.map(|(x, _)| (x * STEPS).round() as i8).collect()
    }

    fn units(&self) -> Vec<f32> {
        self.weight.iter().filter(|w| **w > 0.0).map(|w| w / STEPS).collect()
    }

    /// One for two places that are the same, less the further they are apart.
    fn alike(&self, a: &[i8], b: &[i8]) -> f64 {
        let away = a
            .iter()
            .zip(b)
            .zip(self.units())
            .map(|((a, b), u)| f32::from(i16::from(*a) - i16::from(*b)) * u);
        f64::from(exp(-0.5 * away.map(|x| x * x).sum::<f32>()))
    }

    /// The say of past hours, given by their age in days and their place, in the answer for the hour `ask`: which ones
    /// are heard, and the number by which the error of each is multiplied before they are added up.
    pub fn weigh<'a>(&self, ask: &[i8], past: impl Iterator<Item = (usize, &'a [i8])>) -> Vec<(usize, f64)> {
        match self.try_weigh(ask, past) {
            Ok(answer) => answer.selected,
            Err(failure) => {
                if ABSTENTIONS.fetch_add(1, Ordering::Relaxed) == 0 {
                    eprintln!("station similarity correction disabled for an invalid solve: {failure:?}");
                }
                Vec::new()
            }
        }
    }

    pub fn valid(&self) -> bool {
        self.worth.is_finite()
            && self.worth >= 0.
            && self.noise.is_finite()
            && self.noise > self.worth * (TWINS as f64) * f64::EPSILON
            && self.half_life.is_finite()
            && self.half_life > 0.
            && self.weight.iter().all(|w| w.is_finite() && *w >= 0.)
    }

    pub fn try_weigh<'a>(
        &self,
        ask: &[i8],
        past: impl Iterator<Item = (usize, &'a [i8])>,
    ) -> Result<Weights, SolveFailure> {
        if !self.valid() {
            return Err(SolveFailure::InvalidPrior);
        }
        let units = self.units();
        if ask.len() != units.len() {
            return Err(SolveFailure::Shape);
        }
        let keep = f64::from(exp(-std::f32::consts::LN_2 / self.half_life as f32));
        let fade: Vec<f64> = successors(Some(1.0), |f| Some(f * keep)).take(DAYS + 1).collect();
        let common = |apart: f32, days: usize| self.worth * f64::from(exp(-0.5 * apart)) * fade[days];

        // Every past hour as seen from the hour of interest, the one with most in common first.
        let mut pages: Vec<(f64, usize, usize, Vec<f32>)> = past
            .enumerate()
            .map(|(i, (age, place))| {
                if age == 0 || age > DAYS || place.len() != ask.len() {
                    return Err(SolveFailure::Shape);
                }
                let away = place
                    .iter()
                    .zip(ask)
                    .zip(&units)
                    .map(|((p, a), u)| f32::from(i16::from(*p) - i16::from(*a)) * u);
                let away: Vec<f32> = away.collect();
                let distance = dot(&away, &away);
                if !distance.is_finite() {
                    return Err(SolveFailure::NonFinite);
                }
                Ok((common(distance, age), i, age, away))
            })
            .collect::<Result<_, _>>()?;
        pages.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        pages.truncate(TWINS);

        let mut root = vec![0.0; at(pages.len(), 0)];
        for (i, (_, _, age, place)) in pages.iter().enumerate() {
            for (j, (_, _, other_age, other)) in pages[..i].iter().enumerate() {
                let apart = place.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum();
                root[at(i, j)] = common(apart, age.abs_diff(*other_age));
            }
            root[at(i, i)] = self.worth + self.noise;
        }
        let sides: Vec<f64> = pages.iter().map(|p| p.0).collect();
        let (say, diagnostic) = checked_solve(&root, &sides, self.noise)?;
        Ok(Weights {
            selected: pages.iter().map(|p| p.1).zip(say).collect(),
            diagnostic,
        })
    }
}

/// What a station remembers of its last days, hour by hour and for each age of the forecast.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Logbook {
    /// The first hour.
    start: Hour,
    /// Length of a place.
    size: usize,
    /// `[hour][lead][input]`
    places: Vec<i8>,
    /// Errors in spreads, `[hour][lead]`: of the networks, on which the answers are built, and of what was published.
    networks: Vec<i8>,
    published: Vec<i8>,
}

impl Logbook {
    pub(crate) fn valid(&self, similarity: &Likeness, earliest: Hour, end: Hour) -> bool {
        let n = self.networks.len();
        self.size == similarity.weight.iter().filter(|&&v| v > 0.).count()
            && n.is_multiple_of(LEADS)
            && self.published.len() == n
            && self.size.checked_mul(n) == Some(self.places.len())
            && earliest <= self.start
            && self.start <= end
            && self.start.checked_add((n / LEADS) as Hour).is_some_and(|v| v <= end)
    }
    pub fn new(likeness: &Likeness, start: Hour) -> Self {
        let size = likeness.weight.iter().filter(|w| **w > 0.0).count();
        Self {
            start,
            size,
            places: Vec::new(),
            networks: Vec::new(),
            published: Vec::new(),
        }
    }

    /// Notes the weather that was forecast for an hour and by how many spreads the forecasts missed. NaN if unknown.
    pub fn write(&mut self, hour: Hour, lead: usize, place: &[i8], networks: f32, published: f32) {
        let i = (hour - self.start) as usize * LEADS + lead;
        if i >= self.networks.len() {
            let cells = (i / LEADS + 1) * LEADS;
            self.places.resize(cells * self.size, 0);
            self.networks.resize(cells, UNKNOWN);
            self.published.resize(cells, UNKNOWN);
        }
        self.places[i * self.size..][..self.size].copy_from_slice(place);
        self.networks[i] = pack(networks);
        self.published[i] = pack(published);
    }

    /// Drops everything before an hour.
    pub fn forget(&mut self, before: Hour) {
        let cells = (((before - self.start).max(0) as usize) * LEADS).min(self.networks.len());
        self.places.drain(..cells * self.size);
        self.networks.drain(..cells);
        self.published.drain(..cells);
        self.start = self.start.max(before);
    }

    /// The hours that have a page, known or not.
    pub fn hours(&self) -> Range<Hour> {
        self.start..self.start + (self.networks.len() / LEADS) as Hour
    }

    fn cell(&self, hour: Hour, lead: usize) -> Option<usize> {
        let i = usize::try_from(hour - self.start).ok()? * LEADS + lead;
        (i < self.networks.len()).then_some(i)
    }

    /// The same hour of the days whose errors were known `lead + 1` days before: how many days ago and where.
    fn same_hour<'a>(
        &'a self,
        errors: &'a [i8],
        hour: Hour,
        lead: usize,
        delay: usize,
    ) -> impl Iterator<Item = (usize, usize)> + 'a {
        let known = move |age: usize| Some((age, self.cell(hour - 24 * age as Hour, lead)?));
        (lead + 1 + delay.div_ceil(24)..DAYS)
            .filter_map(known)
            .filter(|(_, i)| errors[*i] != UNKNOWN)
    }

    fn place(&self, i: usize) -> &[i8] {
        &self.places[i * self.size..][..self.size]
    }

    /// By how many spreads the networks are expected to miss an hour, `lead + 1` days ahead, in the weather `place`.
    pub fn shift(&self, likeness: &Likeness, hour: Hour, lead: usize, place: &[i8]) -> f32 {
        self.shift_with_lag(likeness, hour, lead, place, 0)
    }

    pub fn shift_with_lag(&self, likeness: &Likeness, hour: Hour, lead: usize, place: &[i8], delay: usize) -> f32 {
        let past: Vec<(usize, usize)> = self.same_hour(&self.networks, hour, lead, delay).collect();
        let voices = likeness.weigh(place, past.iter().map(|&(age, i)| (age, self.place(i))));
        let error = |i: usize| unpack(self.networks[past[i].1]).clamp(-LOUDEST, LOUDEST);
        voices.iter().map(|&(i, say)| say * f64::from(error(i))).sum::<f64>() as f32
    }

    /// By how much the promised spread of an hour must be multiplied, given how large the published errors were lately:
    /// in similar weather at the same hour, and at the station as a whole. `usual` is their usual mean square.
    pub fn stretch(&self, likeness: &Likeness, usual: f64, hour: Hour, lead: usize, place: &[i8]) -> f32 {
        self.stretch_with_lag(likeness, usual, hour, lead, place, 0)
    }
    pub fn stretch_with_lag(
        &self,
        likeness: &Likeness,
        usual: f64,
        hour: Hour,
        lead: usize,
        place: &[i8],
        delay: usize,
    ) -> f32 {
        if !(self.size == place.len() && likeness.valid() && usual.is_finite() && usual > 0.) {
            ABSTENTIONS.fetch_add(1, Ordering::Relaxed);
            return 1.;
        }
        let size = |i: usize| f64::from(unpack(self.published[i]).powi(2).min(LOUDEST * LOUDEST)) / usual;
        let mean = |trust: f64, sizes: &mut dyn Iterator<Item = (f64, f64)>| {
            let (sum, weight) = sizes.fold((trust, trust), |(sum, weight), (w, size)| (sum + w * size, weight + w));
            sum / weight
        };
        let fade = |days: f64, half_life: f64| 0.5f64.powf(days / half_life);
        let alike = |(age, i)| {
            (
                fade(age as f64, likeness.half_life) * likeness.alike(self.place(i), place),
                size(i),
            )
        };
        let alike = mean(20.0, &mut self.same_hour(&self.published, hour, lead, delay).map(alike));
        // One hour in three is news, the others repeat it.
        let keep = fade(1.0, 60.0 * 24.0);
        let weights = successors(Some(keep.powi(24 * (lead as i32 + 1)) / 3.0), |w| Some(w * keep));
        let hours = (24 * (lead + 1)..24 * DAYS).zip(weights).skip(delay);
        let known = hours.filter_map(|(age, w)| Some((w, self.cell(hour - age as Hour, lead)?)));
        let all = mean(
            200.0,
            &mut known
                .filter(|(_, i)| self.published[*i] != UNKNOWN)
                .map(|(w, i)| (w, size(i))),
        );
        (alike * all).sqrt() as f32
    }

    /// The published errors of 24 hours in a row, in spreads, or `None` if one of them is not known.
    pub fn day(&self, first: Hour, lead: usize) -> Option<[f32; 24]> {
        let errors = from_fn(|h| {
            self.cell(first + h as Hour, lead)
                .map_or(UNKNOWN, |i| self.published[i])
        });
        (!errors.contains(&UNKNOWN)).then(|| errors.map(unpack))
    }
}

fn pack(error: f32) -> i8 {
    if error.is_nan() {
        UNKNOWN
    } else {
        (error * STEPS).round().clamp(-127.0, 127.0) as i8
    }
}

fn unpack(error: i8) -> f32 {
    f32::from(error) / STEPS
}
