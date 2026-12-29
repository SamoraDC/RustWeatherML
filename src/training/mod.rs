//! Everything needed to fit the models (compiled only with `--features train`).

pub mod archive;
pub mod distant;
pub mod evaluate;
pub mod extremes;
pub mod forward;
pub mod history;
pub mod hourly;
pub mod network;
pub mod nowcast;
pub mod open;
pub mod outputs;
pub mod pipeline;
pub mod rain;
pub mod receipts;
pub mod rehearsal;
pub mod school;

use crate::data::LEADS;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

/// Temperature forecasts `[city][hour][lead]`.
pub type Forecasts = Vec<Vec<[f32; LEADS]>>;

/// Runs `work` on every item with a few threads. The answers come back in the order of the items, whoever worked.
pub fn parallel<T: Sync, R: Send>(items: &[T], threads: usize, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let worker = || {
        let turn = || Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < items.len());
        std::iter::from_fn(turn)
            .map(|i| (i, work(&items[i])))
            .collect::<Vec<_>>()
    };
    let mut done: Vec<(usize, R)> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a worker failed"))
            .collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, answer)| answer).collect()
}
