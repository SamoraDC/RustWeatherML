use crate::{
    risk::{dot, flux, hessian_half, linear, pullback, STEP},
    Clock, Error, Flux, Forecast, Input, Outcome, Profile, Schema, BUDGET, CELLS, EDGES, RIDGE, STEPS, TOLERANCE,
};

#[derive(Debug, Clone)]
pub struct Model {
    pub(crate) schema: Schema,
    pub(crate) before: i64,
    pub(crate) clock: Clock,
    pub(crate) rows: u64,
    pub(crate) profiles: Vec<Profile>,
}
fn norm(x: &[Profile]) -> f64 {
    x.iter().map(|p| p.iter().fold(0.0_f64, |u, y| u.max(y.abs()))).sum()
}
fn product(a: &[Profile], b: &[Profile]) -> f64 {
    a.iter().zip(b).map(|(u, v)| dot(u, v)).sum()
}
impl Model {
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
    pub fn trained_before(&self) -> i64 {
        self.before
    }
    pub fn clock(&self) -> Clock {
        self.clock
    }
    pub fn observations(&self) -> u64 {
        self.rows
    }
    pub fn profiles(&self) -> &[Profile] {
        &self.profiles
    }
    pub fn budget(&self) -> f64 {
        norm(&self.profiles)
    }
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.profiles.len() != self.schema.width()
            || self.rows == 0
            || self.budget() > BUDGET + 1e-12
            || self
                .profiles
                .iter()
                .any(|p| !p.iter().all(|x| x.is_finite()) || p.iter().sum::<f64>().abs() > 1e-11)
        {
            return Err(Error::BadModel);
        }
        Ok(())
    }
    pub fn forecast(&self, case: Input<'_>) -> Result<Forecast, Error> {
        if case.stamp.clock != self.clock {
            return Err(Error::ClockMismatch);
        }
        if case.schema != &self.schema {
            return Err(Error::Schema);
        }
        if case.stamp.issued < self.before {
            return Err(Error::NotReady);
        }
        let mut d = [0.; CELLS];
        for (x, p) in case.x.iter().zip(&self.profiles) {
            for (v, a) in d.iter_mut().zip(p) {
                *v += x * a;
            }
        }
        Forecast::adjusted(case.pilot, &d)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub observations: u64,
    pub weight: f64,
    pub initial_crps: f64,
    pub final_crps: f64,
    pub penalized_loss: f64,
    /// Supporting-plane numerical gap for the finite training problem only.
    pub gap: f64,
    pub steps: usize,
    pub budget: f64,
    pub active_features: usize,
}

/// The sufficient statistics have size O(K² + K · CELLS). They do not contain
/// row histories. Use chronological out-of-sample pilots. Never manufacture a
/// receipt timestamp to make a fitted in-sample forecast appear out of sample.
pub struct Trainer {
    schema: Schema,
    before: i64,
    clock: Clock,
    last: Option<(i64, Outcome)>,
    rows: u64,
    total: f64,
    base: f64,
    linear: Vec<Flux>,
    gram: Vec<f64>,
}

impl Trainer {
    pub fn new(schema: Schema, before: i64, clock: Clock) -> Self {
        let n = schema.width();
        Self {
            schema,
            before,
            clock,
            last: None,
            rows: 0,
            total: 0.,
            base: 0.,
            linear: vec![[0.; EDGES]; n],
            gram: vec![0.; n * n],
        }
    }
    pub fn observations(&self) -> u64 {
        self.rows
    }
    /// Inputs ordered by (series, valid time, increasing horizon).
    /// Supply one common report per verification instant at all its horizons.
    pub fn observe(&mut self, case: Input<'_>, truth: Outcome, weight: f64) -> Result<(), Error> {
        if self.schema != *case.schema {
            return Err(Error::Schema);
        }
        if self.clock != case.stamp.clock {
            return Err(Error::ClockMismatch);
        }
        let key = case.stamp.key()?;
        if truth.series != key.0 || truth.valid != key.1 || !truth.value.is_finite() || truth.received < truth.valid {
            return Err(Error::InvalidOutcome);
        }
        if truth.received >= self.before {
            return Err(Error::FutureLabel);
        }
        if let Some((h, old)) = self.last {
            if key <= (old.series, old.valid, h) {
                return Err(Error::KeyOrder);
            }
            if (key.0, key.1) == (old.series, old.valid) && truth != old {
                return Err(Error::MixedOutcome);
            }
        }
        let total = self.total + weight;
        let a = case.pilot.scale() * weight;
        if !(weight > 0. && total > self.total && total.is_finite() && a.is_normal()) {
            return Err(Error::Weight);
        }
        let v = case.pilot.rank(truth.value)?;
        let score = case.pilot.score(truth.value)?;
        let loss = self.base + weight * score;
        // Minimum pilot CRPS is (2 ln 2 - 1) times scale. Bound the mass of the
        // Gram and linear terms conservatively before changing any state.
        if !loss.is_finite() || loss > f64::MAX / 128. || self.rows == u64::MAX {
            return Err(Error::Numerical);
        }
        let g = linear(v);
        let n = case.x.len();
        for (i, &xi) in case.x.iter().enumerate() {
            let mul = a * xi;
            for (cell, &value) in self.linear[i].iter_mut().zip(&g) {
                *cell += mul * value;
            }
            for (j, xj) in case.x[..=i].iter().enumerate() {
                self.gram[i * n + j] += mul * xj;
            }
        }
        self.rows += 1;
        self.total = total;
        self.base = loss;
        self.last = Some((key.2, truth));
        Ok(())
    }

    /// Fit the same problem, retaining a bound on the influence of
    /// unfinished optimization on future CDFs and quantiles. Optional.
    pub fn fit_with_stability(self) -> Result<crate::StableFit, Error> {
        if self.rows == 0 {
            return Err(Error::NoExamples);
        }
        let n = self.schema.width();
        let mut g = vec![0.; n * n];
        for i in 0..n {
            for j in 0..=i {
                g[i * n + j] = self.gram[i * n + j] / self.total;
                g[j * n + i] = g[i * n + j];
            }
        }
        let (model, report) = self.fit()?;
        crate::StableFit::new(model, report, &g)
    }

    pub fn fit(self) -> Result<(Model, Report), Error> {
        self.fit_with_gradient().map(|(model, report, _)| (model, report))
    }
    /// Same fitted model, plus the final penalized gradient, one row per
    /// predictor. For audits, not required for prediction or serialization.
    pub fn fit_with_gradient(mut self) -> Result<(Model, Report, Vec<Profile>), Error> {
        if self.rows == 0 {
            return Err(Error::NoExamples);
        }
        let n = self.schema.width();
        for i in 0..n {
            for j in 0..=i {
                let q = self.gram[i * n + j] / self.total;
                self.gram[i * n + j] = q;
                self.gram[j * n + i] = q;
            }
            for g in &mut self.linear[i] {
                *g /= self.total;
            }
        }
        let obj = Objective {
            base: self.base / self.total,
            gram: self.gram,
            linear: self.linear,
        };
        let (profiles, steps, loss, gap) = obj.minimize()?;
        let (_, gradient) = obj.evaluate(&profiles);
        let final_crps = loss - penalty(&profiles);
        let model = Model {
            schema: self.schema,
            before: self.before,
            clock: self.clock,
            rows: self.rows,
            profiles,
        };
        model.validate()?;
        if final_crps < 0. || !final_crps.is_finite() || !obj.base.is_finite() {
            return Err(Error::Numerical);
        }
        let report = Report {
            observations: self.rows,
            weight: self.total,
            initial_crps: obj.base,
            final_crps,
            penalized_loss: loss,
            gap,
            steps,
            budget: model.budget(),
            active_features: model.profiles.iter().filter(|p| p.iter().any(|&v| v != 0.)).count(),
        };
        Ok((model, report, gradient))
    }
}

struct Objective {
    base: f64,
    gram: Vec<f64>,
    linear: Vec<Flux>,
}
fn penalty(a: &[Profile]) -> f64 {
    RIDGE * STEP * product(a, a)
}

/// Exact minimizer of a linearized risk over a group l1-of-linf ball
/// intersected with one zero-sum constraint per feature.
fn vertex(gradient: &[Profile]) -> Vec<Profile> {
    let mut best = 0.;
    let mut selected = None;
    for (j, g) in gradient.iter().enumerate() {
        let mut order: [usize; CELLS] = std::array::from_fn(|i| i);
        order.sort_by(|&i, &k| g[i].total_cmp(&g[k]));
        let mut p = [0.; CELLS];
        for (i, &k) in order.iter().enumerate() {
            p[k] = if i < CELLS / 2 { BUDGET } else { -BUDGET };
        }
        // Pair the two halves to give exactly zero on flat gradients.
        let inner = BUDGET
            * (0..CELLS / 2)
                .map(|i| g[order[i]] - g[order[i + CELLS / 2]])
                .sum::<f64>();
        if inner < best {
            best = inner;
            selected = Some((j, p));
        }
    }
    let mut a = vec![[0.; CELLS]; gradient.len()];
    if let Some((j, p)) = selected {
        a[j] = p;
    }
    a
}
impl Objective {
    /// Multiply M Z H without a (K · CELLS)^2 matrix.
    fn action(&self, z: &[Flux]) -> Vec<Flux> {
        let n = z.len();
        let hz = z.iter().map(hessian_half).collect::<Vec<_>>();
        let mut out = vec![[0.; EDGES]; n];
        for i in 0..n {
            for j in 0..n {
                let w = self.gram[i * n + j];
                for k in 0..EDGES {
                    out[i][k] += w * hz[j][k];
                }
            }
        }
        out
    }
    fn evaluate(&self, a: &[Profile]) -> (f64, Vec<Profile>) {
        let z = a.iter().map(flux).collect::<Vec<_>>();
        let mut b = self.action(&z);
        let mut loss = self.base + penalty(a);
        let mut grad = Vec::with_capacity(a.len());
        for i in 0..z.len() {
            loss += 2. * dot(&z[i], &self.linear[i]) + dot(&z[i], &b[i]);
            for k in 0..EDGES {
                b[i][k] = 2. * (b[i][k] + self.linear[i][k]);
            }
            let mut row = pullback(&b[i]);
            for (x, &y) in row.iter_mut().zip(&a[i]) {
                *x += 2. * RIDGE * STEP * y;
            }
            grad.push(row);
        }
        (loss, grad)
    }
    fn curve(&self, d: &[Profile]) -> f64 {
        let z = d.iter().map(flux).collect::<Vec<_>>();
        let b = self.action(&z);
        penalty(d) + z.iter().zip(&b).map(|(x, y)| dot(x, y)).sum::<f64>()
    }
    fn minimize(&self) -> Result<(Vec<Profile>, usize, f64, f64), Error> {
        let mut a = vec![[0.; CELLS]; self.linear.len()];
        let mut previous = self.base;
        for i in 0..=STEPS {
            let (loss, grad) = self.evaluate(&a);
            if !loss.is_finite()
                || !grad.iter().flatten().all(|x| x.is_finite())
                || loss > previous + 1e-12 * (1. + previous.abs())
            {
                return Err(Error::Numerical);
            }
            let mut direction = vertex(&grad);
            for (d, x) in direction.iter_mut().zip(&a) {
                for (v, y) in d.iter_mut().zip(x) {
                    *v -= y;
                }
            }
            let gap = -product(&direction, &grad);
            if !gap.is_finite() || gap < -1e-12 * (1. + loss.abs()) {
                return Err(Error::Numerical);
            }
            if gap <= TOLERANCE || i == STEPS {
                return Ok((a, i, loss, gap.max(0.)));
            }
            let curve = self.curve(&direction);
            if !curve.is_finite() || curve <= 0. {
                return Err(Error::Numerical);
            }
            let step = (gap / (2. * curve)).clamp(0., 1.);
            for (d, x) in direction.iter().zip(&mut a) {
                for (y, &v) in x.iter_mut().zip(d) {
                    *y += step * v;
                }
            }
            previous = loss;
        }
        Err(Error::Numerical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oracle_saturates_all_support_inequalities() {
        let g = (0..7)
            .map(|i| std::array::from_fn(|j| ((i + j * 2) as f64).sin()))
            .collect::<Vec<_>>();
        let v = vertex(&g);
        let certificate = g
            .iter()
            .map(|row| {
                let mut r = *row;
                r.sort_by(f64::total_cmp);
                let mid = r[CELLS / 2];
                BUDGET * r.iter().map(|z| (z - mid).abs()).sum::<f64>()
            })
            .fold(0., f64::max);
        assert!((product(&v, &g) + certificate).abs() < 1e-12);
        assert_eq!(norm(&v), BUDGET);
        assert!(v.iter().all(|p| p.iter().sum::<f64>().abs() < 1e-13));
        assert_eq!(norm(&vertex(&[[1.; CELLS]])), 0.);
    }
    #[test]
    fn closed_form_directional_derivative_and_quadratic() {
        let obj = Objective {
            base: 0.8,
            gram: vec![2., 0.1, 0.1, 1.],
            linear: vec![linear(0.6), linear(0.9)],
        };
        let x = vec![std::array::from_fn(|i| if i % 2 == 0 { 0.2 } else { -0.2 }); 2];
        let (loss, grad) = obj.evaluate(&x);
        let d = vertex(&grad);
        assert!(norm(&d) > 0.);
        for t in [-0.3, -0.05, 0.42, 0.73] {
            let here = (0..2)
                .map(|j| std::array::from_fn(|k| x[j][k] + d[j][k] * t))
                .collect::<Vec<_>>();
            let exact = loss + t * product(&grad, &d) + t * t * obj.curve(&d);
            assert!((obj.evaluate(&here).0 - exact).abs() < 1e-12);
        }
    }
}
