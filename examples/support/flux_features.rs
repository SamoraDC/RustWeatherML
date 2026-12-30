//! H51a. A compact row contains the primitive, derived and final inputs.
//! No measured temperature at the target hour is present in this file.
use anyhow::{ensure, Result};
use probability_flux::Pilot;
use rust_weather_ml::{data::N_MODELS, training::rehearsal::TRUST};

pub const NAMES: [&str; 26] = [
    "constant",
    "lead",
    "lead2",
    "uncertainty",
    "dispersion",
    "incomplete",
    "stretch",
    "cloud",
    "shortwave",
    "calm",
    "dry",
    "missing_physics",
    "abs_teacher",
    "abs_members",
    "abs_analog",
    "teacher",
    "members",
    "analog",
    "skew",
    "aifs",
    "teacher_lead",
    "teacher_dispersion",
    "teacher_cloud",
    "teacher_shortwave",
    "members_dry",
    "analog_calm",
];
pub const WIDTH: usize = NAMES.len();
pub const HEADER: usize = 23;
pub const COLUMNS: usize = HEADER + WIDTH;
pub const ROW_BYTES: usize = COLUMNS * 8;

#[derive(Copy, Clone)]
pub struct Reading {
    pub network: f32,
    pub rms: f32,
    pub shift: f32,
    pub stretch: f32,
    pub teacher: f32,
    pub members: [f32; N_MODELS],
    pub weather: [f32; 4], // dew, total cloud cover, speed (km/h), shortwave
}

#[derive(Copy, Clone, Debug)]
pub struct Row(pub [f64; COLUMNS]);

impl Reading {
    pub fn make(self, city: usize, valid: i64, lead: usize, delay: usize) -> Result<Row> {
        let Reading {
            network,
            rms,
            shift,
            stretch,
            teacher,
            members,
            weather,
        } = self;
        ensure!([network, rms, shift, stretch, teacher].iter().all(|n| n.is_finite()));
        ensure!(rms > 0. && stretch > 0. && lead < 3 && (1..=24).contains(&delay));
        ensure!(weather.iter().chain(&members).all(|x| !x.is_infinite()));
        let own = f64::from(network + TRUST[lead] * rms * shift);
        let [n, sd, h, j, t] = [network, rms, shift, stretch, teacher].map(f64::from);
        let s = (sd * j).clamp(0.2, 10.);
        let m = (2. * own + t) / 3.;
        Pilot::new(m, s)?;
        let members = members.map(f64::from);
        let [dew, cover, kmh, radiation] = weather.map(f64::from);
        let available = members.iter().copied().filter(|x| x.is_finite());
        let count = available.clone().count() as f64;
        ensure!(count > 0.);
        let b = available.clone().sum::<f64>() / count;
        let d = (available.clone().map(|u| (u - b).powi(2)).sum::<f64>() / count).sqrt();
        let c3 = available.map(|u| (u - b).powi(3)).sum::<f64>() / count;
        let l = lead as f64 - 1.;
        let p = (s - 1.2) / (s + 1.2);
        let v = (d - s) / (d + s);
        let fraction = (7. - count) / 7.;
        let adjust = (s - sd) / (s + sd);
        let fill = |x: f64| if x.is_finite() { x.clamp(-1., 1.) } else { 0. };
        let wind = kmh / 3.6;
        let raw = [
            (cover - 50.) / 50.,
            radiation / 400. - 1.,
            if wind >= 0. {
                (4. - wind) / (4. + wind)
            } else {
                f64::NAN
            },
            (members[2] - dew - 6.) / 6.,
        ];
        let u = raw.iter().filter(|x| !x.is_finite()).count() as f64 / 4.;
        let [c, r, w, g] = raw.map(fill);
        let a = fill((t - own) / s);
        let b0 = fill((b - own) / (2. * s));
        let e = fill((own - n) / s);
        let k = fill(c3 / (2. * (d + 0.25).powi(3)));
        let f = fill((members[6] - b) / (2. * s));
        let features = [
            1.,
            l,
            l * l,
            p,
            v,
            fraction,
            adjust,
            c,
            r,
            w,
            g,
            u,
            a.abs(),
            b0.abs(),
            e.abs(),
            a,
            b0,
            e,
            k,
            f,
            a * l,
            a * v,
            a * c,
            a * r,
            b0 * g,
            e * w,
        ];
        ensure!(features.iter().all(|v| (-1.0..=1.0).contains(v)));
        let mut cell = [0.; COLUMNS];
        cell[..9].copy_from_slice(&[
            city as f64,
            valid as f64,
            (lead + 1) as f64,
            delay as f64,
            n,
            sd,
            h,
            j,
            t,
        ]);
        cell[9..16].copy_from_slice(&members);
        cell[16..HEADER].copy_from_slice(&[dew, cover, kmh, radiation, own, m, s]);
        cell[HEADER..].copy_from_slice(&features);
        Ok(Row(cell))
    }
}

impl Row {
    pub fn pilot(&self) -> Result<Pilot> {
        Ok(Pilot::new(self.0[21], self.0[22])?)
    }
    pub fn x(&self) -> &[f64] {
        &self.0[HEADER..]
    }
    pub fn append(&self, out: &mut Vec<u8>) {
        for x in self.0 {
            let n = if x.is_nan() { f64::NAN } else { x };
            out.extend_from_slice(&n.to_le_bytes());
        }
    }
    pub fn parse(b: &[u8], city: usize, valid: i64, lead: usize, delay: usize) -> Result<Self> {
        ensure!(b.len() == ROW_BYTES);
        let x: [f64; COLUMNS] = std::array::from_fn(|j| f64::from_le_bytes(b[j * 8..(j + 1) * 8].try_into().unwrap()));
        let row = Reading {
            network: x[4] as f32,
            rms: x[5] as f32,
            shift: x[6] as f32,
            stretch: x[7] as f32,
            teacher: x[8] as f32,
            members: std::array::from_fn(|i| x[9 + i] as f32),
            weather: std::array::from_fn(|i| x[16 + i] as f32),
        }
        .make(city, valid, lead, delay)?;
        ensure!(
            row.0.iter().zip(x).all(|(a, b)| *a == b || a.is_nan() && b.is_nan()),
            "inconsistent H51 inputs"
        );
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_units_and_missing_member() {
        let mut sample = Reading {
            network: 23.,
            rms: 1.,
            shift: 0.,
            stretch: 2.,
            teacher: 26.,
            members: [24.; 7],
            weather: [17., 100., 14.4, 0.],
        };
        sample.members[6] = f32::NAN;
        let row = sample.make(6, 99, 0, 1).unwrap();
        assert_eq!(row.pilot().unwrap().center(), 24.);
        assert!(row.x()[9].abs() < 2e-8);
        assert_eq!(row.x()[19], 0.);
        assert_eq!(row.x()[5], 1. / 7.);
        assert_eq!(row.x()[11], 0.);
        sample.weather = [f32::NAN, f32::NAN, -1., f32::NAN];
        let row = sample.make(6, 99, 2, 24).unwrap();
        assert_eq!(&row.x()[7..12], &[0., 0., 0., 0., 1.]);
        assert!(row.x().iter().all(|v| v.is_finite()));
        sample.members = [f32::NAN; 7];
        assert!(sample.make(6, 99, 2, 24).is_err());
    }
}
