//! Calibration primitives and a retrospective diagnostic retained for the
//! historical trials. New secondary fits must consume the prospective outputs
//! from training::forward, never fitted values from this backcast.

use super::{parallel, Forecasts};
use crate::{
    clock::Hour,
    data::{CitySeries, LEADS},
    features::raw::{self, Raw},
    models::{
        logbook::{Likeness, Logbook},
        master::Master,
        paths::Paths,
        workshop::{possible_days, Apprentice, Estimate, School},
    },
    stations::STATIONS,
};
use std::{array::from_fn, ops::Range};

/// How far apart one standard deviation of an input puts two hours in the logbooks; the other inputs do not matter.
/// Together with the numbers below, learned once by least squares from four million pairs of errors made in 2024 at some
/// 500 stations far from our cities.
const LIKENESS: [(&str, f32); 19] = [
    ("v", 1.69),
    ("gust", 1.41),
    ("u", 1.02),
    ("cape", 0.89),
    ("d_meteofrance_seamless", 0.67),
    ("db3", 0.67),
    ("season_cos", 0.53),
    ("dev_v", 0.43),
    ("cloud", 0.43),
    ("d_gem_seamless", 0.39),
    ("d_ecmwf_ifs025", 0.38),
    ("d_icon_seamless", 0.36),
    ("rad_6h", 0.35),
    ("gfs_cloud", 0.32),
    ("d_jma_seamless", 0.29),
    ("rad", 0.26),
    ("ws", 0.26),
    ("dev_gust", 0.24),
    ("dev_u", 0.22),
];
const WORTH: f64 = 0.098;
const NOISE: f64 = 0.974;
const HALF_LIFE: f64 = 51.6;
/// The answers of the logbook are a little shy.
pub const TRUST: [f32; LEADS] = [1.31, 1.16, 1.18];
/// A single error counts as at most this many squared spreads.
const LOUDEST: f32 = 9.0;

pub fn likeness() -> Likeness {
    let weight = |name: &String| LIKENESS.iter().find(|(n, _)| n == name).map_or(0.0, |(_, w)| *w);
    Likeness {
        weight: raw::names().iter().map(weight).collect(),
        worth: WORTH,
        noise: NOISE,
        half_life: HALF_LIFE,
    }
}

pub struct Rehearsal {
    /// Ready for other networks: everything else in it is settled.
    pub school: School,
    /// Values under the final fitted rule, for in-sample calibration checks only.
    pub published: Vec<Vec<[Estimate; LEADS]>>,
    pub paths: [Paths; LEADS],
}

/// Diagnostic only. Its mixing rule and typical scale are fitted using the
/// complete interval being shown. These values are neither out-of-time
/// predictions nor valid inputs to any learner evaluated over that interval.
pub fn rehearse(
    masters: Vec<Master>,
    cities: &[CitySeries],
    trees: &Forecasts,
    days: Range<Hour>,
    threads: usize,
) -> Rehearsal {
    let quiet = [0.0; LEADS];
    let mut school = School {
        masters,
        likeness: likeness(),
        trust: TRUST,
        trees: quiet,
        usual: 1.0,
        reach: quiet,
    };
    let numbers: Vec<usize> = (0..cities.len()).collect();
    let raws = parallel(&numbers, threads, |&city| {
        Raw::new(&STATIONS[city], &cities[city], None)
    });
    let new = |city: usize| Apprentice::new(&school, cities[city].start);
    let networks = parallel(&numbers, threads, |&city| {
        new(city).networks(&school.masters, &raws[city], days.end - 1)
    });
    let publish = |school: &School| -> (Vec<_>, Vec<Logbook>) {
        let one = |&city: &usize| {
            let new = Apprentice::new(school, cities[city].start);
            new.publish(school, &raws[city], networks[city].clone(), &trees[city], days.end - 1)
        };
        parallel(&numbers, threads, one).into_iter().unzip()
    };
    let known = |(city, series): (usize, &CitySeries)| -> Vec<(usize, usize, f32)> {
        let cases = (0..series.len()).filter(|i| days.contains(&series.hour(*i)));
        cases
            .map(|i| (city, i, series.obs[i].temp))
            .filter(|case| !case.2.is_nan())
            .collect()
    };
    let cases: Vec<_> = cities.iter().enumerate().flat_map(known).collect();
    let hours = || cases.iter().copied();

    // First without the trees, which shows how much they are missed.
    let (own, _) = publish(&school);
    school.trees = from_fn(|lead| say(hours().map(|(c, i, truth)| (own[c][i][lead].value, trees[c][i][lead], truth))));
    let size = |(city, i, truth): (usize, usize, f32), lead: usize| {
        let (ours, theirs) = (own[city][i][lead].value, trees[city][i][lead]);
        let theirs = if theirs.is_nan() { ours } else { theirs };
        let error = (truth - ours - school.trees[lead] * (theirs - ours)) / networks[city][i][lead].spread;
        (!error.is_nan()).then(|| f64::from((error * error).min(LOUDEST)))
    };
    let sizes = || (0..LEADS).flat_map(|lead| hours().filter_map(move |hour| size(hour, lead)));
    school.usual = sizes().sum::<f64>() / sizes().count().max(1) as f64;

    let (published, mut books) = publish(&school);
    let miss = |(city, i, truth): (usize, usize, f32), lead: usize| {
        let Estimate { value, spread } = published[city][i][lead];
        (truth - value) / spread
    };
    school.reach = from_fn(|lead| reach(hours().map(|hour| miss(hour, lead))));
    books.iter_mut().for_each(|book| book.forget(days.start));
    let paths = possible_days(books.iter());
    Rehearsal {
        school,
        published,
        paths,
    }
}

/// Least squares for `truth = (1 - w) · ours + w · theirs`, from `(ours, theirs, truth)`. The weight is a share.
pub fn say(cases: impl Iterator<Item = (f32, f32, f32)>) -> f32 {
    let pull = |(ours, theirs, truth): (f32, f32, f32)| (f64::from(theirs - ours), f64::from(truth - ours));
    let known = cases
        .map(pull)
        .filter(|(away, error)| !away.is_nan() && !error.is_nan());
    let (both, own) = known.fold((0.0, 0.0), |(both, own), (away, error)| {
        (both + away * error, own + away * away)
    });
    if own > 0.0 {
        (both / own).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// The size that four in five errors do not exceed.
pub fn reach(errors: impl Iterator<Item = f32>) -> f32 {
    let mut sizes: Vec<f32> = errors.map(f32::abs).filter(|e| !e.is_nan()).collect();
    sizes.sort_by(f32::total_cmp);
    sizes.get(sizes.len() * 4 / 5).copied().unwrap_or(0.0)
}
