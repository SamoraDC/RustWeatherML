//! What is learned from the errors of networks that had not seen the days in question.
#![cfg(feature = "train")]

#[path = "common/city.rs"]
mod artificial;
#[path = "common/network.rs"]
mod small;

use artificial::{city, spoil, HOURS};
use rust_weather_ml::{
    data::{CitySeries, LEADS},
    features::raw::{self, Raw},
    models::{
        master::{Master, Scales},
        workshop::{Apprentice, Estimate},
    },
    stations::STATIONS,
    training::{
        extremes::{offsets, Case},
        rehearsal::{reach, rehearse, say},
    },
};

#[test]
fn the_trees_are_heard_as_much_as_they_deserve() {
    // Our errors are 1, 1, -1, -1 and theirs 2, -2, 2, -2: independent, with four times the variance.
    let truth = 20.0;
    let cases =
        [(1.0, 2.0), (1.0, -2.0), (-1.0, 2.0), (-1.0, -2.0)].map(|(ours, trees)| (truth + ours, truth + trees, truth));
    assert!((say(cases.into_iter()) - 0.2).abs() < 1e-6);
    // Unknown values are left out, and nobody gets less than nothing or more than everything.
    let holes = cases
        .into_iter()
        .chain([(f32::NAN, 1.0, 2.0), (1.0, f32::NAN, 2.0), (1.0, 2.0, f32::NAN)]);
    assert!((say(holes) - 0.2).abs() < 1e-6);
    assert_eq!(say([(20.0, 25.0, 19.0), (20.0, 15.0, 21.0)].into_iter()), 0.0);
    assert_eq!(say([(20.0, 21.0, 25.0), (20.0, 19.0, 15.0)].into_iter()), 1.0);
    assert_eq!(say(std::iter::empty()), 0.0);
}

#[test]
fn four_in_five_errors_are_within_reach() {
    let errors = (1..=1000).map(|k| {
        if k % 2 == 0 {
            k as f32 / 1000.0
        } else {
            -k as f32 / 1000.0
        }
    });
    assert!((reach(errors.chain([f32::NAN])) - 0.8).abs() < 2e-3);
}

/// The extreme misses 0.6 of the surplus everywhere, plus something of its own at each station.
#[test]
fn a_station_with_few_days_leans_on_the_others() {
    let own = [1.0, -1.0, 3.0];
    let days = [400, 400, 20];
    let case = |city: usize, day: usize| {
        let gap = 0.3 + 0.1 * (day % 5) as f32;
        Case {
            city,
            gap,
            miss: 0.6 * gap + own[city],
        }
    };
    let cases: Vec<Case> = (0..3)
        .flat_map(|city| (0..days[city]).map(move |day| case(city, day)))
        .collect();
    let (surplus, offset) = offsets(&cases, 4);
    assert!((surplus - 0.6).abs() < 1e-5);
    // The average station lacks 1 °C. 20 days are worth as much as that knowledge; no day at all, nothing.
    let expected = [1.0, 1.0 - 2.0 * 400.0 / 420.0, 2.0, 1.0];
    offset
        .iter()
        .zip(expected)
        .for_each(|(a, b)| assert!((a - b).abs() < 1e-5, "{offset:?}"));
}

fn masters() -> Vec<Master> {
    let scales = Scales {
        mean: vec![10.0; raw::N],
        scale: vec![20.0; raw::N],
        unit: 1.5,
    };
    [3, 4]
        .map(|seed| Master::new(raw::names(), scales.clone(), small::numbers(raw::N, seed, -4.4, -1.5)))
        .to_vec()
}

fn trees(series: &CitySeries) -> Vec<[f32; LEADS]> {
    let raw = Raw::new(&STATIONS[0], series, None);
    (0..series.len())
        .map(|i| std::array::from_fn(|lead| raw.mean(i, lead) + 0.4))
        .collect()
}

#[test]
fn the_rehearsal_publishes_like_the_real_thing() {
    let cities = [city()];
    let start = cities[0].start;
    let days = start + 60 * 24..start + 95 * 24;
    let trees = vec![trees(&cities[0])];
    let rehearsal = rehearse(masters(), &cities, &trees, days.clone(), 2);
    let school = &rehearsal.school;
    let raw = Raw::new(&STATIONS[0], &cities[0], None);
    let (published, _) = Apprentice::new(school, start).forecast(school, &raw, &trees[0], days.end - 1);
    let same =
        |a: &Estimate, b: &Estimate| a.value.to_bits() == b.value.to_bits() && a.spread.to_bits() == b.spread.to_bits();
    assert!(published
        .iter()
        .flatten()
        .zip(rehearsal.published[0].iter().flatten())
        .all(|(a, b)| same(a, b)));

    // Four in five truths of those days are inside the ranges, and the errors have the usual size.
    for lead in 0..LEADS {
        let hours = (60 * 24..95 * 24).filter(|i| !cities[0].obs[*i].temp.is_nan());
        let inside = |i: &usize| {
            let Estimate { value, spread } = published[*i][lead];
            (cities[0].obs[*i].temp - value).abs() <= school.reach[lead] * spread
        };
        let share = hours.clone().filter(inside).count() as f64 / hours.count() as f64;
        assert!((share - 0.8).abs() < 0.01, "lead {lead}: {share}");
        assert!((0.0..=1.0).contains(&school.trees[lead]));
    }
    assert!(
        school.usual > 0.0 && rehearsal.paths.iter().all(|p| p.is_empty()),
        "the station sleeps every night"
    );
}

#[test]
fn the_rehearsal_never_sees_what_comes_after_it() {
    let honest = city();
    let mut spoiled = honest.clone();
    let end = 90 * 24;
    for i in end..HOURS {
        spoiled.obs[i].temp = 60.0;
        (0..LEADS).for_each(|lead| spoil(&mut spoiled, i, lead));
    }
    let days = honest.start + 60 * 24..honest.start + end as i64;
    let trees = vec![trees(&honest)];
    let [a, b] = [honest, spoiled].map(|series| rehearse(masters(), &[series], &trees, days.clone(), 2));
    assert_eq!(a.school, b.school);
    assert!(a.published[0][..end]
        .iter()
        .flatten()
        .zip(b.published[0].iter().flatten())
        .all(|(a, b)| a.value.to_bits() == b.value.to_bits()));
}
