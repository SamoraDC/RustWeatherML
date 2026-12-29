use crate::{
    algebra::{add, dot, Matrix, Solver},
    Case, Dataset, Error, Estimate, Hour, Layout,
};
use std::collections::BTreeMap;
const PROJECTION: f64 = 0.0001;
const RIDGE: f64 = 0.001;

/// The default subtracts the variance across groups of twice the linear part
/// of the improvement. A coefficient of zero is the unprotected control.
#[derive(Debug, Clone, Copy)]
pub struct Fit {
    pub group_penalty: f64,
}
impl Default for Fit {
    fn default() -> Self {
        Self { group_penalty: 4. }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub(crate) layout: Layout,
    pub(crate) stop: Hour,
    pub(crate) gamma: Vec<f64>, // q columns of p controls, contiguous.
    pub(crate) point: Head,
    pub(crate) size: Head,
}
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Head {
    pub(crate) level: Vec<f64>,
    pub(crate) step: Vec<f64>,
}
#[derive(Debug, Clone, Copy)]
pub struct Solution {
    /// Average training reduction in squared loss before clipping.
    pub unbounded_gain: f64,
    pub geographic_variance: f64,
    pub ridge_cost: f64,
    /// Maximum absolute discrepancy in the penalized normal equation identity.
    pub identity_error: f64,
    pub smallest_pivot: f64,
    pub largest_pivot: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Diagnostics {
    pub rows: usize,
    pub stations: usize,
    pub groups: usize,
    pub location: Solution,
    pub scale: Solution,
    /// Largest norm of a floating-point residual, divided by the diagonal
    /// penalty and 1 + parameter norm. A diagnostic, not interval arithmetic.
    pub worst_scaled_residual: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Correction {
    pub location: f64,
    pub relative_scale: f64,
}
impl Correction {
    pub fn apply(self, anchor: Estimate) -> Result<Estimate, Error> {
        anchor.validate()?;
        if !(-1.0..=1.0).contains(&self.location) || !(-0.25..=0.25).contains(&self.relative_scale) {
            return Err(Error::Bounds);
        }
        let out = Estimate {
            mean: anchor.mean + self.location,
            scale: anchor.scale * (1. + self.relative_scale),
        };
        out.validate()?;
        Ok(out)
    }
}

struct Group {
    sites: usize,
    gram: Matrix,
    rhs: Vec<f64>,
}
struct Statistics {
    cells: Vec<Group>,
    weight: Vec<(usize, f64)>,
    gram: Matrix,
    gamma: Vec<f64>,
    innovation: Matrix,
    current: Solver,
    worst: f64,
}
fn project(cross: &Matrix, gamma: &[f64], p: usize, i: usize) -> Vec<f64> {
    // E_g[U_i (X,R)ᵀ].
    let mut row = cross.row(p + i).to_vec();
    for (j, &weight) in gamma[i * p..(i + 1) * p].iter().enumerate() {
        add(&mut row, -weight, cross.row(j));
    }
    row
}
impl Statistics {
    fn build(d: &Dataset) -> Result<Self, Error> {
        let p = d.layout.current;
        let q = d.layout.revision;
        let n = p + q;
        let mut index = BTreeMap::new();
        let mut cells = Vec::new();
        let mut weight = Vec::new();
        for s in &d.sites {
            let g = *index.entry(s.group).or_insert_with(|| {
                cells.push(Group {
                    sites: 0,
                    gram: Matrix::zero(n),
                    rhs: vec![0.; n],
                });
                cells.len() - 1
            });
            cells[g].sites += 1;
            weight.push((g, 1. / s.rows as f64));
        }
        if d.len() < n || cells.len() < 2 {
            return Err(Error::InsufficientData);
        }
        for (g, w) in &mut weight {
            *w /= cells[*g].sites as f64;
        }
        for (sample, row) in d.rows.iter().zip(d.inputs.chunks_exact(n)) {
            let (g, w) = weight[sample.site];
            let cell = &mut cells[g];
            cell.gram.outer(row, w);
            add(&mut cell.rhs, w * sample.response, row);
        }
        let mut gram = Matrix::zero(n);
        let share = 1. / cells.len() as f64;
        for cell in &mut cells {
            cell.gram.mirror();
            add(&mut gram.values, share, &cell.gram.values);
        }
        let mut worst = 0.;
        let residualize = Solver::new(gram.top(p), PROJECTION)?;
        let mut gamma = Vec::with_capacity(p * q);
        for i in 0..q {
            gamma.extend(residualize.solve(&gram.row(p + i)[..p], &mut worst)?);
        }
        let mut innovation = Matrix::zero(q);
        for i in 0..q {
            let u = project(&gram, &gamma, p, i);
            for j in 0..=i {
                innovation.set(i, j, u[p + j] - dot(&u[..p], &gamma[p * j..p * (j + 1)]));
            }
        }
        innovation.mirror();
        let current = Solver::new(gram.top(p), RIDGE)?;
        Ok(Self {
            cells,
            weight,
            gram,
            gamma,
            innovation,
            current,
            worst,
        })
    }

    fn head(&mut self, penalty: f64) -> Result<(Head, Solution), Error> {
        let q = self.innovation.n;
        let p = self.gram.n - q;
        let mut aty = vec![0.; p];
        let share = 1. / self.cells.len() as f64;
        for g in &self.cells {
            add(&mut aty, share, &g.rhs[..p]);
        }
        let level = self.current.solve(&aty, &mut self.worst)?;
        let mut slopes = Vec::new();
        let mut mean = vec![0.; q];
        for g in &self.cells {
            // Partial out the current forecast separately in every cell.
            let mut slope = vec![0.; q];
            for i in 0..q {
                let u = project(&g.gram, &self.gamma, p, i);
                let uy = g.rhs[p + i] - dot(&self.gamma[p * i..p * (i + 1)], &g.rhs[..p]);
                slope[i] = uy - dot(&u[..p], &level);
            }
            add(&mut mean, share, &slope);
            slopes.push(slope);
        }
        let mut covariance = Matrix::zero(q);
        for slope in &mut slopes {
            add(slope, -1., &mean);
            covariance.outer(slope, share);
        }
        covariance.mirror();
        let mut total = self.innovation.clone();
        add(&mut total.values, penalty, &covariance.values);
        let solver = Solver::new(total, RIDGE)?;
        let step = solver.solve(&mean, &mut self.worst)?;
        let linear = dot(&step, &mean);
        let variance = penalty * covariance.quadratic(&step);
        let cost = RIDGE * dot(&step, &step);
        let gain = 2. * linear - self.innovation.quadratic(&step);
        let mismatch = (gain - linear - variance - cost).abs();
        if !mismatch.is_finite() || mismatch > 1e-9 * (1. + linear.abs()) || gain < -1e-10 {
            return Err(Error::Residual);
        }
        let report = Solution {
            unbounded_gain: gain,
            geographic_variance: variance,
            ridge_cost: cost,
            identity_error: mismatch,
            smallest_pivot: solver.smallest,
            largest_pivot: solver.largest,
        };
        Ok((Head { level, step }, report))
    }

    fn update_target(&mut self, d: &Dataset, head: &Head) {
        let p = d.layout.current;
        let n = self.gram.n;
        let mut adjusted = vec![0.; p];
        for (weights, &coefficient) in self.gamma.chunks_exact(p).zip(&head.step) {
            add(&mut adjusted, coefficient, weights);
        }
        for cell in &mut self.cells {
            cell.rhs.fill(0.);
        }
        for (sample, row) in d.rows.iter().zip(d.inputs.chunks_exact(n)) {
            let (g, w) = self.weight[sample.site];
            let (x, r) = row.split_at(p);
            let step = (dot(r, &head.step) - dot(x, &adjusted)).clamp(-1., 1.);
            let rest = sample.response - dot(x, &head.level).clamp(-4., 4.) - step;
            let ratio = (std::f64::consts::FRAC_PI_2.sqrt() * rest.abs() / sample.scale - 1.).clamp(-1., 3.);
            add(&mut self.cells[g].rhs, w * ratio, row);
        }
    }
}

impl Dataset {
    pub fn fit(&self, config: Fit) -> Result<(Model, Diagnostics), Error> {
        if !(0.0..=1e4).contains(&config.group_penalty) {
            return Err(Error::Bounds);
        }
        let mut stats = Statistics::build(self)?;
        let (point, location) = stats.head(config.group_penalty)?;
        stats.update_target(self, &point);
        let (size, scale) = stats.head(config.group_penalty)?;
        let report = Diagnostics {
            rows: self.len(),
            stations: self.sites.len(),
            groups: stats.cells.len(),
            location,
            scale,
            worst_scaled_residual: stats.worst,
        };
        let model = Model {
            layout: self.layout,
            stop: self.stop,
            gamma: stats.gamma,
            point,
            size,
        };
        Ok((model, report))
    }
}

impl Model {
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn trained_before(&self) -> Hour {
        self.stop
    }

    fn check(&self, case: &Case) -> Result<(), Error> {
        self.layout.matches(case.layout)?;
        if case.key.issue < self.stop {
            return Err(Error::Timing);
        }
        Ok(())
    }
    /// Recalibration based only on the current forecast, without the revision.
    pub fn current(&self, case: &Case) -> Result<Estimate, Error> {
        self.check(case)?;
        let (x, _) = case.features();
        let estimate = Estimate {
            mean: case.base.mean + dot(x, &self.point.level).clamp(-4., 4.),
            scale: case.base.scale * (1. + dot(x, &self.size.level)).clamp(0.40, 2.),
        };
        estimate.validate()?;
        Ok(estimate)
    }
    /// The incremental response is available separately for a previously issued anchor.
    pub fn correction(&self, case: &Case) -> Result<Correction, Error> {
        self.check(case)?;
        let (x, r) = case.features();
        let (mut mean, mut size) = (0., 0.);
        for (i, column) in self.gamma.chunks_exact(self.layout.current).enumerate() {
            let u = r[i] - dot(x, column);
            mean += u * self.point.step[i];
            size += u * self.size.step[i];
        }
        if !mean.is_finite() || !size.is_finite() {
            return Err(Error::Residual);
        }
        Ok(Correction {
            location: mean.clamp(-1., 1.),
            relative_scale: size.clamp(-0.25, 0.25),
        })
    }
    pub fn predict(&self, case: &Case) -> Result<Estimate, Error> {
        self.correction(case)?.apply(self.current(case)?)
    }

    pub fn revise(&self, case: &Case, anchor: Estimate, received: Hour) -> Result<Estimate, Error> {
        if received > case.key.issue {
            return Err(Error::Timing);
        }
        self.correction(case)?.apply(anchor)
    }
}
