//! Elementary functions written from zero.
//!
//! The same input gives the same bits on every machine, which the functions of the operating system do not promise, and
//! the compiler can work on many values at once. Both matter while a network is being trained.

/// `eˣ`. Beyond the range of an `f32` it stays at the edge.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    /// 1.5 · 2²³. Adding it rounds to a whole number, which can then be read from the last bits.
    const ROUND: f32 = 12_582_912.0;
    /// ln 2 in two parts. The first has so few digits that its multiples are exact.
    const LN2: (f32, f32) = (0.693_359_4, -2.121_944_4e-4);
    let x = x.clamp(-87.0, 88.0);
    // eˣ = 2ⁿ eʳ with |r| <= ln 2 / 2, where seven terms of the series are enough.
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = x - n * LN2.0 - n * LN2.1;
    let series = 1.0 + r / 6.0;
    let series = 1.0 + r * (1.0 / 5.0) * series;
    let series = 1.0 + r * (1.0 / 4.0) * series;
    let series = 1.0 + r * (1.0 / 3.0) * series;
    let series = 1.0 + r * (1.0 / 2.0) * series;
    let series = 1.0 + r * series;
    let power = shifted.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23;
    series * f32::from_bits(power)
}

/// `1 / (1 + e⁻ˣ)`, the slope of [`softplus`].
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `ln(1 + eˣ)`: a positive number that grows like `x`.
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    // ln(1 + u) = 2 (s + s³/3 + s⁵/5 + …) with s = u / (2 + u) <= 1/3.
    let u = exp(-x.abs());
    let s = u / (2.0 + u);
    let t = s * s;
    let series = [11.0, 9.0, 7.0, 5.0, 3.0, 1.0]
        .iter()
        .fold(0.0, |sum, k| 1.0 / k + t * sum);
    x.max(0.0) + 2.0 * s * series
}

/// Standard normal density for 0 <= z < 39. A base-2 range reduction
/// keeps the Taylor argument in [-ln(2)/2, ln(2)/2]. Split ln(2) so that
/// the first product with n is exact. Delay gradual underflow until the
/// final multiplication. The f32 activation kernel is unsuitable here.
fn density(z: f64) -> f64 {
    const INV_ROOT_TAU: f64 = 0.398_942_280_401_432_7;
    const HI: f64 = 0.693_359_375;
    const LO: f64 = -0.000_212_194_440_054_690_58;
    let t = -0.5 * z * z;
    let n = (t * std::f64::consts::LOG2_E).round();
    let r = (t - n * HI) - n * LO;
    let mut p = 1.;
    for k in (1..=14).rev() {
        p = 1. + r * p / f64::from(k);
    }
    let power = |e: i32| f64::from_bits(((1023 + e) as u64) << 52);
    (INV_ROOT_TAU * p * power(n as i32 + 128)) * power(-128)
}

/// Probability below -z for z >= 2. Laplace's continued fraction for
/// Mills' ratio avoids subtracting two numbers close to one half.
/// The omitted positive term is bracketed by consecutive truncations.
/// Lee, Ann. Inst. Statist. Math. 44 (1992), 107–120.
fn tail(z: f64, phi: f64) -> f64 {
    let mut r = 0.;
    for k in (1..=112).rev() {
        r = f64::from(k) / (z + r);
    }
    phi / (z + r)
}

/// Density of the normal curve at `z`, and the chance of falling below `z`.
pub fn normal(z: f64) -> (f64, f64) {
    let x = z.abs();
    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x >= 39. {
        return (0., if z.is_sign_negative() { 0. } else { 1. });
    }
    let phi = density(x);
    let q = if x < 2. {
        // Positive terms for the area between 0 and x. Here the residual
        // tail is always above .022, far from catastrophic cancellation.
        let mut p = 1.;
        for k in (1..=24).rev() {
            p = 1. + x * x * p / f64::from(2 * k + 1);
        }
        0.5 - phi * (x * p)
    } else {
        tail(x, phi)
    };
    (phi, if z.is_sign_negative() { q } else { 1. - q })
}

/// Random numbers that anybody can repeat: the splitmix64 generator.
#[derive(Debug, Clone)]
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn roll(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// From 0 to 1, without 1.
    pub fn unit(&mut self) -> f32 {
        (self.roll() >> 40) as f32 / (1 << 24) as f32
    }

    /// A whole number below `n`.
    pub fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.roll()) * n as u128) >> 64) as usize
    }
}
