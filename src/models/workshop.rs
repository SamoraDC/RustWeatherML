//! The shared networks and the stations at work.
//!
//! Day after day a station is forecast with what was known when the forecast was issued, and then learns from what it
//! measured. It keeps one memory for each age of the forecast, because a forecast made three days ahead errs in its own
//! way, and for each network. Networks trained from different starting points differ by chance, so they are averaged.
//!
//! Then the logbook of the station says how the networks went wrong in similar weather, the trees have their say, and
//! the size of the latest errors decides how much the forecast promises.

use super::{
    apprentice::{Memory, Recall},
    logbook::{Likeness, Logbook, DAYS},
    master::{Master, View},
    paths::Paths,
};
use crate::{
    clock::{to_local, Hour},
    data::{CitySeries, LEADS},
    features::raw::{Past, Raw},
    stations::{Station, STATIONS},
};
use chrono::Timelike;
use serde::{Deserialize, Serialize};
use std::{array::from_fn, collections::VecDeque};

const DAY: usize = 24;
/// The networks were trained on one row every three hours; here every hour teaches.
const SHARE: f64 = 1.0 / 3.0;
/// The memories in the bundle stay this many days behind the data, so that the forecast job can rebuild what the
/// station knew when it issued the newest of the past forecasts.
const BEHIND: usize = LEADS + 1;
/// The inputs of the oldest forecasts reach this many hours back for the errors of the station, so what is older is
/// stored that much earlier.
const REACH: usize = LEADS * DAY;
/// Hours of past day-ahead forecasts that travel in the bundle: the daily models look back 28 days.
const KEPT: usize = 35 * DAY;

/// A temperature and one standard deviation of its error, both in °C. NaN without any weather model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub value: f32,
    pub spread: f32,
}

impl Estimate {
    const NONE: Self = Self {
        value: f32::NAN,
        spread: f32::NAN,
    };

    /// `base` plus the average correction. The spreads are averaged as variances.
    fn average(base: f32, networks: impl ExactSizeIterator<Item = (f64, f64)>) -> Self {
        let n = networks.len() as f64;
        let (sum, squares) = networks.fold((0.0, 0.0), |(a, b), (add, spread)| (a + add, b + spread * spread));
        Self {
            value: base + (sum / n) as f32,
            spread: (squares / n).sqrt() as f32,
        }
    }
}

/// What all stations share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct School {
    pub masters: Vec<Master>,
    pub likeness: Likeness,
    /// By days ahead: how much of what the logbook says is believed.
    pub trust: [f32; LEADS],
    /// By days ahead: the say of the trees in the published forecast.
    pub trees: [f32; LEADS],
    /// Usual mean square of a published error, in squared spreads of the networks.
    pub usual: f64,
    /// By days ahead: four times in five the truth is within this many published spreads.
    pub reach: [f32; LEADS],
}

impl School {
    /// The weather of an hour as the logbooks write it down. All networks scale their inputs alike.
    fn place(&self, row: &[f32]) -> Vec<i8> {
        self.likeness.place(&self.masters[0].scales.apply(row))
    }
}

/// The school and what every station carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Workshop {
    pub school: School,
    /// In `STATIONS` order.
    pub stations: Vec<Apprentice>,
}

impl Workshop {
    pub(crate) fn valid(&self, inputs: &[String], end: Hour) -> bool {
        let school = &self.school;
        let Some(first) = school.masters.first() else {
            return false;
        };
        let checked = school
            .masters
            .iter()
            .all(|m| m.valid(inputs) && m.scales == first.scales)
            && school.likeness.valid()
            && school.likeness.weight.len() == inputs.len()
            && school.trust.iter().all(|v| v.is_finite() && *v >= 0.)
            && school.trees.iter().all(|v| (0.0..=1.).contains(v))
            && school.usual > 0.
            && school.usual.is_finite()
            && school.reach.iter().all(|v| v.is_finite() && *v > 0.);
        checked
            && self.stations.len() == STATIONS.len()
            && self.stations.iter().all(|station| {
                let next = station.next;
                next <= end
                    && next.checked_sub((DAYS * DAY) as Hour).is_some()
                    && next.rem_euclid(24) == 0
                    && (station.past.is_none() || next == end - (BEHIND * DAY) as Hour)
                    && station.memories.len() == school.masters.len()
                    && station.memories.iter().flatten().all(|m| m.valid(first.directions()))
                    && station.book.valid(&school.likeness, next - (DAYS * DAY) as Hour, end)
                    && station.past.as_ref().is_none_or(|p| p.valid(next - 1 - REACH as Hour))
                    && station
                        .earlier
                        .as_ref()
                        .is_none_or(|p| p.valid(next - 1 - (REACH + DAY) as Hour))
                    && (station.frozen.is_empty()
                        || (station.past.is_some()
                            && station.frozen.len() == station.recent.len()
                            && station.frozen.iter().zip(&station.recent).all(|(row, old)| {
                                row[0].map(|v| v[0]) == *old
                                    && row
                                        .iter()
                                        .flatten()
                                        .all(|v| v[0].is_finite() && v[1].is_finite() && v[1] > 0.)
                            })))
                    && station.recent.len() <= KEPT
                    && station.recent.iter().flatten().all(|x| x.is_finite())
            })
    }

    /// Forecasts issued at hour `now` for one station; see [`Apprentice::forecast`].
    pub fn forecast(
        &self,
        city: usize,
        station: &Station,
        series: &CitySeries,
        trees: &[[f32; LEADS]],
        now: Hour,
    ) -> Vec<[Estimate; LEADS]> {
        let apprentice = &self.stations[city];
        // Nominal and delayed queries have different oldest necessary reports.
        // A late download must not discard a day that the nominal snapshot had kept.
        let past = if series.report_delay() > 0 && series.start <= apprentice.next - (REACH + DAY) as Hour {
            apprentice.earlier.as_ref().or(apprentice.past.as_ref())
        } else {
            apprentice.past.as_ref()
        };
        let raw = Raw::new(station, series, past);
        apprentice.forecast(&self.school, &raw, trees, now).0
    }

    /// The possible days of the next forecasts.
    pub fn paths(&self) -> [Paths; LEADS] {
        possible_days(self.stations.iter().map(|a| &a.book))
    }
}

/// The published errors of whole local days at all the stations, for each age of the forecast.
pub fn possible_days<'a>(books: impl Iterator<Item = &'a Logbook> + Clone) -> [Paths; LEADS] {
    possible_days_before(books, Hour::MAX)
}

/// A complete residual day must end before the exclusive prefix cutoff.
pub(crate) fn possible_days_before<'a>(
    books: impl Iterator<Item = &'a Logbook> + Clone,
    until: Hour,
) -> [Paths; LEADS] {
    let midnights = |(book, station): (&'a Logbook, &Station)| -> Vec<(&'a Logbook, Hour)> {
        let local = |hour: Hour| to_local(hour, station.tz).hour();
        let whole = |h: &Hour| h + 24 <= until && local(*h) == 0 && local(h + 24) == 0;
        book.hours().filter(whole).map(|h| (book, h)).collect()
    };
    let first: Vec<_> = books.zip(&STATIONS).flat_map(midnights).collect();
    from_fn(|lead| Paths::new(first.iter().filter_map(|(book, hour)| book.day(*hour, lead)).collect()))
}

/// Opens a station and lets it live through the data before midnight `end`. Gives the station, ready to travel in the
/// bundle, and the forecasts that it would have published on the way.
pub fn enrol(
    school: &School,
    station: &Station,
    series: &CitySeries,
    trees: &[[f32; LEADS]],
    end: Hour,
) -> (Apprentice, Vec<[Estimate; LEADS]>) {
    let raw = Raw::new(station, series, None);
    let new = Apprentice::new(school, series.start);
    let (forecasts, book) = new.forecast(school, &raw, trees, end - 1);
    (new.trained(school, &raw, end, &forecasts, book), forecasts)
}

/// What a station carries from one job to the next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Apprentice {
    /// Midnight UTC of the first day that is not in the memories.
    next: Hour,
    /// `[network][lead]`.
    memories: Vec<[Memory; LEADS]>,
    book: Logbook,
    /// What the errors up to `REACH` hours before `next` left behind for the inputs of the networks.
    past: Option<Past>,
    /// One extra day for delayed-report stress without changing existing warm starts.
    #[serde(default)]
    earlier: Option<Past>,
    /// Published day-ahead forecasts that the memories can no longer rebuild, without their spread, oldest first. The
    /// last one is for the hour before `next + BEHIND` days. `None` without any weather model.
    recent: Vec<Option<f32>>,
    /// Issued during an expanding-window rehearsal. Preserve all three leads
    /// when the new recurrent state is reconstructed on overlapping days.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen: Vec<[Option<[f32; 2]>; LEADS]>,
}

impl Apprentice {
    /// A station that opens at midnight `first` and knows nothing yet.
    pub fn new(school: &School, first: Hour) -> Self {
        let empty = |m: &Master| from_fn(|_| Memory::new(m.directions()));
        Self {
            next: first,
            memories: school.masters.iter().map(empty).collect(),
            book: Logbook::new(&school.likeness, first),
            past: None,
            earlier: None,
            recent: Vec::new(),
            frozen: Vec::new(),
        }
    }

    /// Build the current networks' internal state, but use *only* the forecasts
    /// and errors obtained prospectively for the cross-model correction layers.
    #[cfg(feature = "train")]
    pub fn from_rehearsal(
        school: &School,
        station: &Station,
        series: &CitySeries,
        end: Hour,
        issued: &[[Estimate; LEADS]],
        book: Logbook,
    ) -> Self {
        assert_eq!(series.hour(series.len()), end);
        assert_eq!(issued.len(), series.len());
        assert!(book.hours().end <= end);
        let raw = Raw::new(station, series, None);
        let mut station = Self::new(school, series.start).trained(school, &raw, end, issued, book);
        let first = issued.len() - station.recent.len();
        station.frozen = issued[first..]
            .iter()
            .map(|row| row.map(|p| p.value.is_finite().then_some([p.value, p.spread])))
            .collect();
        station
    }

    /// Forecasts issued at hour `now` for the whole grid, `[hour][lead]`, and the logbook with every error that is
    /// known by then. `trees` is the opinion of the trees, NaN where they have none.
    ///
    /// Hours that are over show what would have been published at the time, which is how the daily models judge the
    /// forecasts. For the coming hours the station uses every complete day.
    pub fn forecast(
        &self,
        school: &School,
        raw: &Raw,
        trees: &[[f32; LEADS]],
        now: Hour,
    ) -> (Vec<[Estimate; LEADS]>, Logbook) {
        self.publish(school, raw, self.networks(&school.masters, raw, now), trees, now)
    }

    /// The same, when the opinion of the networks is already there.
    pub fn publish(
        &self,
        school: &School,
        raw: &Raw,
        networks: Vec<[Estimate; LEADS]>,
        trees: &[[f32; LEADS]],
        now: Hour,
    ) -> (Vec<[Estimate; LEADS]>, Logbook) {
        self.publish_with(school, raw, networks, trees, now, |_| (school.trees, school.usual))
    }

    /// The per-hour mixing rule may depend only on an already available prefix.
    pub(crate) fn publish_with(
        &self,
        school: &School,
        raw: &Raw,
        networks: Vec<[Estimate; LEADS]>,
        trees: &[[f32; LEADS]],
        now: Hour,
        rule: impl Fn(Hour) -> ([f32; LEADS], f64),
    ) -> (Vec<[Estimate; LEADS]>, Logbook) {
        let (series, mut out, mut book) = (raw.series(), networks, self.book.clone());
        let trained_until = self.next + (BEHIND * DAY) as Hour;
        for i in 0..series.len() {
            let hour = series.hour(i);
            if !self.frozen.is_empty() && hour < trained_until {
                let first = trained_until - self.frozen.len() as Hour;
                out[i] = if hour >= first {
                    self.frozen[(hour - first) as usize]
                        .map(|a| a.map_or(Estimate::NONE, |[value, spread]| Estimate { value, spread }))
                } else {
                    [Estimate::NONE; LEADS]
                };
                // The book already contains these *out-of-time* errors.
                continue;
            }
            let (mix, usual) = rule(hour);
            for lead in 0..LEADS {
                let plain = out[i][lead];
                let Some(row) = raw.row(i, lead).filter(|_| !plain.value.is_nan()) else {
                    continue;
                };
                let place = school.place(&row);
                let shift = book.shift_with_lag(&school.likeness, hour, lead, &place, series.report_delay());
                let own = plain.value + school.trust[lead] * plain.spread * shift;
                let trees = Some(trees[i][lead]).filter(|t| !t.is_nan()).unwrap_or(own);
                let value = own + mix[lead] * (trees - own);
                let stretch = book.stretch_with_lag(&school.likeness, usual, hour, lead, &place, series.report_delay());
                out[i][lead] = Estimate {
                    value,
                    spread: plain.spread * stretch,
                };
                if hour <= now {
                    let [networks, published] = [plain.value, value].map(|v| (series.obs[i].temp - v) / plain.spread);
                    book.write(hour, lead, &place, networks, published);
                }
            }
        }
        let kept = self.next + (BEHIND * DAY) as Hour - self.recent.len() as Hour;
        for (value, hour) in self.recent.iter().zip(kept..) {
            if let Some(i) = series.index(hour).filter(|i| out[*i][0].value.is_nan()) {
                out[i][0].value = value.unwrap_or(f32::NAN);
            }
        }
        (out, book)
    }

    /// What the networks and the fading memories say, before anything else is considered.
    pub fn networks(&self, masters: &[Master], raw: &Raw, now: Hour) -> Vec<[Estimate; LEADS]> {
        let series = raw.series();
        let mut out = vec![[Estimate::NONE; LEADS]; series.len()];
        let (first, mut memories) = self.resume(masters, raw);
        // The memories as they were after each of the last days, the newest first. A new station knew nothing on any of
        // them; for the others the bundle holds only one state and the first days serve to rebuild the rest.
        let depth = LEADS + 1 + usize::from(series.report_delay() > 1);
        let remembered = if self.past.is_none() { depth } else { 1 };
        let mut known: VecDeque<_> = vec![recall(&memories); remembered].into();
        for day in (first..series.len()).step_by(DAY) {
            let views = look(masters, raw, day);
            for (i, views) in (day..).zip(&views) {
                for (lead, views) in views.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
                    // A forecast `lead + 1` days ahead was issued when that many days, and the day of issue, were open.
                    let over = series.hour(i) <= now;
                    // At hour h of the nominal issue day the preceding UTC
                    // day has been complete for h+1 hours. If it has not arrived
                    // yet, use the preceding day's snapshot instead.
                    let issued = if over {
                        series.hour(i) - (DAY * (lead + 1)) as Hour
                    } else {
                        now
                    };
                    let lag = usize::from((issued.rem_euclid(DAY as Hour) as usize) + 1 < series.report_delay());
                    if let Some(station) = known.get(if over { lead + 1 + lag } else { lag }) {
                        let answers = views.iter().zip(station).map(|(view, s)| view.forecast(&s[lead]));
                        out[i][lead] = Estimate::average(raw.mean(i, lead), answers);
                    }
                }
            }
            if series.hour(day) + DAY as Hour <= now {
                learn(&mut memories, masters, raw, day, &views);
                known.push_front(recall(&memories));
                known.truncate(depth);
            }
        }
        out
    }

    /// Where the grid takes over, and the memories at that moment: days without any data only fade.
    fn resume(&self, masters: &[Master], raw: &Raw) -> (usize, Vec<[Memory; LEADS]>) {
        let start = raw.series().start;
        let missed = (start - self.next).max(0) / DAY as Hour;
        let mut memories = self.memories.clone();
        for (memory, master) in memories.iter_mut().zip(masters) {
            memory
                .iter_mut()
                .for_each(|m| m.fade(master.keep().powi(missed as i32)));
        }
        ((self.next - start).max(0) as usize, memories)
    }

    /// The same station after living through the data before midnight `end`, when it published `forecasts` and wrote
    /// down their errors in `book`.
    fn trained(
        &self,
        school: &School,
        raw: &Raw,
        end: Hour,
        forecasts: &[[Estimate; LEADS]],
        mut book: Logbook,
    ) -> Self {
        let masters = &school.masters;
        let next = end - (BEHIND * DAY) as Hour;
        let stop = raw
            .series()
            .index(next)
            .expect("the data reach the end of the training");
        let (first, mut memories) = self.resume(masters, raw);
        for day in (first..stop).step_by(DAY) {
            learn(&mut memories, masters, raw, day, &look(masters, raw, day));
        }
        book.forget(next - (DAYS * DAY) as Hour);
        let last = stop + BEHIND * DAY;
        let recent = forecasts[last.saturating_sub(KEPT)..last].iter().map(|f| f[0].value);
        Self {
            next,
            memories,
            book,
            past: Some(raw.past(stop - 1 - REACH)),
            earlier: stop
                .checked_sub(1 + REACH + DAY)
                .filter(|i| *i >= DAY - 1)
                .map(|i| raw.past(i)),
            recent: recent.map(|v| Some(v).filter(|v| !v.is_nan())).collect(),
            frozen: Vec::new(),
        }
    }
}

fn recall(memories: &[[Memory; LEADS]]) -> Vec<[Recall; LEADS]> {
    memories.iter().map(|m| from_fn(|lead| m[lead].recall())).collect()
}

/// The day that starts at position `day` as the networks see it, `[hour][lead][network]`; empty without any model.
fn look(masters: &[Master], raw: &Raw, day: usize) -> Vec<[Vec<View>; LEADS]> {
    let see = |i: usize, lead: usize| match raw.row(i, lead) {
        Some(row) => masters.iter().map(|m| m.look(&row)).collect(),
        None => Vec::new(),
    };
    let hours = day..(day + DAY).min(raw.series().len());
    hours.map(|i| from_fn(|lead| see(i, lead))).collect()
}

/// One day passes, and every memory learns how the forecasts of its age did on it.
fn learn(memories: &mut [[Memory; LEADS]], masters: &[Master], raw: &Raw, day: usize, views: &[[Vec<View>; LEADS]]) {
    for (memory, master) in memories.iter_mut().zip(masters) {
        memory.iter_mut().for_each(|m| m.fade(master.keep()));
    }
    for (i, views) in (day..).zip(views) {
        for (lead, views) in views.iter().enumerate() {
            let error = f64::from(raw.error(i, lead));
            for (memory, view) in memories.iter_mut().zip(views).filter(|_| !error.is_nan()) {
                view.teach(&mut memory[lead], error, SHARE);
            }
        }
    }
}
