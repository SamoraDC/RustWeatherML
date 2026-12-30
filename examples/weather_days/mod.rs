//! Research-only fixed path sampler. All computations are on *whole* 24-hour trajectories.
//! Callers control the split, observation availability, clock and cohort.
use std::array::from_fn;

pub type Hours = [f64; 24];

pub fn sample<T>(archive: &[T], n: usize) -> Vec<&T> {
    let max = n.min(archive.len());
    (0..max).map(|k| &archive[k * archive.len() / max]).collect()
}

pub fn errors(obs: &Hours, mean: &Hours, scale: &Hours) -> Hours {
    from_fn(|t| {
        assert!(obs[t].is_finite() && mean[t].is_finite() && scale[t].is_finite() && scale[t] > 0.);
        (25. * (obs[t] - mean[t]) / scale[t]).round().clamp(-127., 127.) / 25.
    })
}

pub fn scenario(mean: &Hours, scale: &Hours, error: &Hours) -> Hours {
    from_fn(|t| mean[t] + scale[t] * error[t])
}

pub fn bounds(h: &Hours) -> [f64; 2] {
    [
        h.iter().copied().fold(f64::INFINITY, f64::min),
        h.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    ]
}

/// Use weighted midpoints of the probability steps, rescaled to the endpoint observations.
/// At equal weights these are the empirical positions i / (n - 1) used in Rust.
pub fn quantiles(mut data: Vec<(f64, f64)>) -> [f64; 3] {
    assert!(data.iter().all(|(x, w)| x.is_finite() && w.is_finite() && *w >= 0.));
    data.retain(|row| row.1 > 0.);
    assert!(!data.is_empty());
    data.sort_by(|a, b| a.0.total_cmp(&b.0));
    if data.len() == 1 {
        return [data[0].0; 3];
    }
    let mut grid = vec![0.; data.len()];
    for i in 1..data.len() {
        grid[i] = grid[i - 1] + 0.5 * (data[i - 1].1 + data[i].1);
    }
    let total = grid[grid.len() - 1];
    assert!(total > 0. && total.is_finite());
    [0.1, 0.5, 0.9].map(|q| {
        let z = total * q;
        let hi = grid.partition_point(|&u| u < z).max(1).min(grid.len() - 1);
        let lo = hi - 1;
        let step = grid[hi] - grid[lo];
        if step == 0. {
            return data[hi].0;
        }
        data[lo].0 + (data[hi].0 - data[lo].0) * ((z - grid[lo]) / step)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_weights_reproduce_linear_quantiles() {
        for n in 1..=200 {
            let q = quantiles((0..n).rev().map(|i| (i as f64, 0.7)).collect());
            for (a, t) in q.into_iter().zip([0.1, 0.5, 0.9]) {
                assert!((a - t * (n - 1) as f64).abs() < 1e-10);
            }
        }
        assert_eq!(quantiles(vec![(1., 0.), (5., 1.), (7., 0.)]), [5.; 3]);
    }
    #[test]
    fn samples_do_not_accidentally_duplicate_days() {
        let a: Vec<_> = (0..301).collect();
        let dates = sample(&a, 200);
        assert!(dates.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(*dates[199], 299);
        assert_eq!(sample(&a[..8], 200).len(), 8);
        assert!(sample(&a[..0], 200).is_empty());
    }
}
