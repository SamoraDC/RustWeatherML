//! Features for the hourly temperature models.

use super::mean;
use crate::{
    data::{
        open_meteo::MODELS, CitySeries, CAPE, CLOUD, DEW, GFS_CLOUD, GUST, LEADS, N_MODELS, PRESSURE, RADIATION, WIND,
        WIND_DIR,
    },
    stations::Station,
};
use std::f32::consts::TAU;

const ICON: usize = 2; // position of DWD ICON in `MODELS`
const BIAS_DAYS: usize = 28;

pub const N: usize = 35 + 2 * N_MODELS;

pub fn names() -> Vec<String> {
    let per_model = |prefix: &'static str| MODELS.iter().map(move |m| format!("{prefix}_{}", m.key));
    let own = |list: &'static [&'static str]| list.iter().map(|s| s.to_string());
    own(&["lead", "mean", "std", "range", "models"])
        .chain(per_model("d"))
        .chain(own(&["bias_24h", "bias_1d", "bias_3d", "bias_7d", "bias_28d"]))
        .chain(own(&[
            "hour_sin",
            "hour_cos",
            "hour_sin2",
            "hour_cos2",
            "season_sin",
            "season_cos",
            "solar_hour",
        ]))
        .chain(own(&["dt24", "dt3", "lat", "lon", "elevation", "city"]))
        .chain(own(&[
            "dew_gap",
            "cloud",
            "wind",
            "wind_u",
            "wind_v",
            "gust",
            "pressure",
            "radiation",
        ]))
        .chain(own(&["dp24", "radiation_6h", "cape", "gfs_cloud"]))
        .chain(per_model("bias_28d"))
        .collect()
}

#[derive(Clone, Copy)]
struct Consensus {
    mean: f32,
    std: f32,
    range: f32,
    models: f32,
}

fn consensus(models: &[f32; N_MODELS]) -> Consensus {
    let valid = || models.iter().copied().filter(|v| !v.is_nan());
    let n = valid().count();
    let mean = mean(valid(), 1);
    let spread: f32 = valid().map(|v| (v - mean).powi(2)).sum();
    Consensus {
        mean,
        std: if n > 1 {
            (spread / (n - 1) as f32).sqrt()
        } else {
            f32::NAN
        },
        range: valid().fold(f32::MIN, f32::max) - valid().fold(f32::MAX, f32::min),
        models: n as f32,
    }
}

/// Feature builder for one city.
pub struct Hourly<'a> {
    city: usize,
    station: &'a Station,
    series: &'a CitySeries,
    consensus: Vec<[Consensus; LEADS]>,
    /// Observed minus day-ahead consensus, and minus each day-ahead model.
    error: Vec<f32>,
    model_error: Vec<[f32; N_MODELS]>,
}

impl<'a> Hourly<'a> {
    pub fn new(city: usize, station: &'a Station, series: &'a CitySeries) -> Self {
        let consensus: Vec<_> = series
            .temp
            .iter()
            .map(|leads| leads.each_ref().map(consensus))
            .collect();
        let error = consensus
            .iter()
            .zip(&series.obs)
            .map(|(c, o)| o.temp - c[0].mean)
            .collect();
        let model_error = series
            .temp
            .iter()
            .zip(&series.obs)
            .map(|(t, o)| t[0].map(|m| o.temp - m))
            .collect();
        Self {
            city,
            station,
            series,
            consensus,
            error,
            model_error,
        }
    }

    pub fn series(&self) -> &'a CitySeries {
        self.series
    }

    pub fn station(&self) -> &'a Station {
        self.station
    }

    pub fn city(&self) -> usize {
        self.city
    }

    /// Standard deviation between the models.
    pub fn spread(&self, i: usize, lead: usize) -> f32 {
        self.consensus[i][lead].std
    }

    /// Multi-model mean temperature: the baseline that the trees correct.
    pub fn mean(&self, i: usize, lead: usize) -> f32 {
        self.consensus[i][lead].mean
    }

    /// Features for hour `i` as forecast `lead + 1` days ahead, or `None` without any model.
    pub fn row(&self, i: usize, lead: usize) -> Option<[f32; N]> {
        let c = self.consensus[i][lead];
        if c.mean.is_nan() {
            return None;
        }
        // A late thermometer moves the rolling edge. Same-hour biases must also
        // keep the hour of day, so the first admissible slot moves a whole day.
        let delay = self.series.report_delay();
        let latest = 24 * (lead + 1) + delay;
        let known = 24 * (lead + 1 + delay.div_ceil(24));
        let back = |hours: usize| i.checked_sub(hours);
        let bias = |days: usize| mean((0..days).filter_map(|d| back(known + 24 * d)).map(|j| self.error[j]), 1);
        let change = |hours: usize| back(hours).map_or(f32::NAN, |j| c.mean - self.consensus[j][lead].mean);

        let phys = &self.series.phys[i][lead];
        let past = |hours: usize, k: usize| back(hours).map_or(f32::NAN, |j| self.series.phys[j][lead][k]);
        let direction = phys[WIND_DIR].to_radians();
        let (solar, season) = self.sun(i);
        let (h, s) = (solar * TAU / 24.0, season * TAU);

        let mut row = [f32::NAN; N];
        let mut at = 0;
        let mut put = |values: &[f32]| {
            row[at..at + values.len()].copy_from_slice(values);
            at += values.len();
        };
        put(&[(lead + 1) as f32, c.mean, c.std, c.range, c.models]);
        put(&self.series.temp[i][lead].map(|m| m - c.mean));
        put(&[
            mean((0..24).filter_map(|k| back(latest + k)).map(|j| self.error[j]), 8),
            bias(1),
            bias(3),
            bias(7),
            bias(BIAS_DAYS),
        ]);
        put(&[
            h.sin(),
            h.cos(),
            (2.0 * h).sin(),
            (2.0 * h).cos(),
            s.sin(),
            s.cos(),
            solar,
        ]);
        put(&[change(24), change(3)]);
        put(&[
            self.station.lat as f32,
            self.station.lon as f32,
            self.station.elevation_m as f32,
            self.city as f32,
        ]);
        put(&[self.series.temp[i][lead][ICON] - phys[DEW], phys[CLOUD], phys[WIND]]);
        put(&[
            -phys[WIND] * direction.sin(),
            -phys[WIND] * direction.cos(),
            phys[GUST],
            phys[PRESSURE],
            phys[RADIATION],
        ]);
        put(&[
            phys[PRESSURE] - past(24, PRESSURE),
            mean((0..6).map(|k| past(k, RADIATION)), 1),
            phys[CAPE],
            phys[GFS_CLOUD],
        ]);
        put(&std::array::from_fn::<f32, N_MODELS, _>(|m| {
            mean(
                (0..BIAS_DAYS)
                    .filter_map(|d| back(known + 24 * d))
                    .map(|j| self.model_error[j][m]),
                1,
            )
        }));
        debug_assert_eq!(at, N);
        Some(row)
    }

    /// Local solar hour and position in the year, see [`super::sun`].
    pub fn sun(&self, i: usize) -> (f32, f32) {
        super::sun(self.station, self.series.hour(i))
    }
}
