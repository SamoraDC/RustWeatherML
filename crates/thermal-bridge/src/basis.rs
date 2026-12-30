//! Bounded features shared by the fit, validation and inference.
use crate::{Error, Input, HISTORY};
use std::{array::from_fn, f64::consts::TAU};

pub(crate) const POS: usize = 96;
pub(crate) const WID: usize = 32;
pub(crate) const NEWEST: usize = 0;

/// The controls have no recorded inference API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Full,
    LevelOnly,
    Rotated,
    Null,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    pub reports: usize,
    pub local_level: f64,
    pub velocity_variance: f64,
    pub displacement_hours: f64,
    pub reliability: f64,
    pub transported_celsius: f64,
    pub residual_sd: f64,
    pub outside_slope_range: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Basis {
    pub x: [f64; POS],
    pub z: [f64; WID],
    pub scale: f64,
}
impl Basis {
    pub fn valid(&self) -> bool {
        self.x.iter().chain(&self.z).all(|x| (-1.0..=1.).contains(x)) && (0.25..=4.).contains(&self.scale)
    }
}

fn unit(x: f64) -> f64 {
    x.clamp(-1., 1.)
}
fn compressed(x: f64) -> f64 {
    x / (1. + x.abs())
}
fn scale(v: f64) -> f64 {
    v.clamp(0.25, 4.)
}
fn error(x: f64) -> f64 {
    unit(x / 4.)
}

pub(crate) fn features(
    frame: &Input,
    gap: u8,
    variant: Variant,
    control: Option<[f64; 9]>,
) -> Result<(Basis, Geometry), Error> {
    let h = &frame.history;
    let e = h.map(|s| s.report.map(|o| (o.celsius - s.guide.celsius).clamp(-6., 6.)));
    let first = e[0].ok_or(Error::LastReportAbsent)?;
    let level_only = variant == Variant::LevelOnly;
    let v: [f64; 9] = match (variant, control) {
        (Variant::Rotated, Some(s)) if s.iter().all(|a| (-3.0..=3.0).contains(a)) => s,
        (Variant::Rotated, _) | (_, Some(_)) => return Err(Error::WrongVariant),
        (Variant::LevelOnly, None) => [0.; 9],
        (_, None) => from_fn(|j| {
            let (end, start) = if j == 8 {
                (frame.target, frame.two_hours_before)
            } else {
                (h[j].guide, h[j + 2].guide)
            };
            ((end.celsius - start.celsius) / 2.).clamp(-3., 3.)
        }),
    };
    // Inverse-variance, recency-weighted projection onto intercept and forecast velocity.
    let mut w: [f64; 8] = from_fn(|j| {
        if e[j].is_some() {
            (-0.5 * j as f64).exp2() / scale(h[j].guide.scale).powi(2)
        } else {
            0.
        }
    });
    let total = w.iter().sum::<f64>();
    for a in &mut w {
        *a /= total;
    }
    let avg = |f: &dyn Fn(usize) -> f64| w.iter().enumerate().map(|(i, a)| a * f(i)).sum::<f64>();
    let err = |i: usize| e[i].unwrap_or(0.);
    let level = avg(&err);
    let velocity = avg(&|i| v[i]);
    let variance = avg(&|i| (v[i] - velocity).powi(2));
    let cov = avg(&|i| (err(i) - level) * (v[i] - velocity));
    let denom = variance + 0.25;
    let delay = (cov / denom).clamp(-2., 2.);
    let reliability = variance / denom;
    let transfer = (delay * (v[8] - velocity)).clamp(-3., 3.);
    let residual = avg(&|i| (err(i) - level - delay * (v[i] - velocity)).powi(2)).sqrt();
    let vrange = || {
        v[..8]
            .iter()
            .copied()
            .zip(w)
            .filter(|(_, weight)| *weight > 0.)
            .map(|p| p.0)
    };
    let outside = v[8] < vrange().fold(f64::INFINITY, f64::min) || v[8] > vrange().fold(f64::NEG_INFINITY, f64::max);
    let geometry = Geometry {
        reports: w.iter().filter(|w| **w > 0.).count(),
        local_level: level,
        velocity_variance: variance,
        displacement_hours: delay,
        reliability,
        transported_celsius: transfer,
        residual_sd: residual,
        outside_slope_range: outside,
    };
    let scale0 = scale(h[0].guide.scale);
    let scale1 = scale(frame.target.scale);
    let ratio = compressed((scale1 / scale0).ln());
    let standardized = scale1 * avg(&|i| err(i) / scale(h[i].guide.scale));
    let range = |a: usize, b: usize, default: f64| {
        let present = || e[a..b].iter().flatten().copied();
        let n = present().count();
        if n == 0 {
            default
        } else {
            present().sum::<f64>() / n as f64
        }
    };
    let solar = TAU * f64::from(frame.solar_hour_at_report) / 24.;
    let (sin, cos) = solar.sin_cos();
    let (sin2, cos2) = (2. * solar).sin_cos();
    let last = error(first);
    let prev = range(1, 3, first);
    let prior = range(3, 7, 0.);
    let day = range(0, HISTORY, 0.);
    let yday = err(HISTORY - gap as usize);
    let signed_trend = error(first - prev);
    let scatter = avg(&|i| (err(i) - level).powi(2)).sqrt();
    let recent_variation = compressed(scatter);
    let proportion = e.iter().flatten().count() as f64 / HISTORY as f64;
    let reports = || h.iter().filter_map(|s| s.report);
    let integer = reports().filter(|o| o.celsius.fract() == 0.).count() as f64 / reports().count() as f64;
    let t = unit((frame.target.celsius - 15.) / 25.);
    let last_std = compressed(first / scale0);
    let l0 = compressed(scale0.ln());
    let l1 = compressed(scale1.ln());
    let context = [
        1.,
        sin,
        cos,
        sin2,
        cos2,
        ratio,
        l0,
        l1,
        recent_variation,
        integer,
        proportion,
        t,
    ];
    let mut timing = [
        delay / 2.,
        transfer / 3.,
        velocity / 3.,
        v[8] / 3.,
        unit((v[8] - velocity) / 3.),
        reliability,
    ];
    let mut difficulty = [
        compressed(residual),
        compressed((v[8] - velocity).abs() / denom.sqrt()),
        reliability,
        transfer.abs() / 3.,
        v[8].abs() / 3.,
        velocity.abs() / 3.,
        delay.abs() / 2.,
        f64::from(u8::from(outside)),
    ];
    if level_only {
        timing.fill(0.);
        difficulty.fill(0.);
    }
    // The first four blocks are transfer factors on four different error scales.
    let mut x = [0.; POS];
    for (block, val) in x
        .as_chunks_mut::<18>()
        .0
        .iter_mut()
        .take(4)
        .zip([last, error(prev), error(prior), error(day)])
    {
        for (q, a) in block.iter_mut().zip(context.iter().chain(&timing)) {
            *q = val * a;
        }
    }
    x[72..84].copy_from_slice(&[
        error(level),
        error(standardized),
        error(yday),
        error(e[1].unwrap_or(first)),
        last_std,
        signed_trend,
        error(range(7, 13, 0.)),
        error(first - day),
        last * last.abs(),
        compressed(level / scale0),
        error(first * scale1 / scale0),
        error(range(1, 7, first)),
    ]);
    x[84..90].copy_from_slice(&[1., sin, cos, sin2, cos2, t]);
    x[90..].copy_from_slice(&timing);
    let mut z = [0.; WID];
    z[..12].copy_from_slice(&context);
    z[12..24].copy_from_slice(&[
        last.abs(),
        last_std.abs(),
        signed_trend.abs(),
        recent_variation * 2. - 1.,
        compressed(scatter / scale0),
        error(level).abs(),
        error(yday).abs(),
        error(day).abs(),
        error(first - day).abs(),
        ratio.abs(),
        error(prev).abs(),
        compressed((first - prev).abs() / scale0),
    ]);
    z[24..].copy_from_slice(&difficulty);
    Ok((Basis { x, z, scale: scale1 }, geometry))
}
