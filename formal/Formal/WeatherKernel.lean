import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Tactic
import Mathlib.Algebra.Order.Star.Real

/-!
# Weather similarity as a valid covariance

Rows x are already scaled by the chosen weather weights. Time is a nonnegative
integer age. The amplitude and decay rate must be nonnegative. The proof uses
the Schur product theorem and an entrywise exponential, not a matrix exponential.
It holds on any finite set of selected neighbours, including duplicated rows.
The Rust approximation of exp and rounding of matrix entries are separate issues.
-/

open Matrix
namespace WeatherKernel
noncomputable section
variable {n : ℕ}
local notation "M" => Matrix (Fin n) (Fin n) ℝ

theorem outer (x : Fin n → ℝ) : (vecMulVec x x).PosSemidef := by
  simpa using posSemidef_vecMulVec_self_star x

theorem power {K : M} (h : K.PosSemidef) (r : ℕ) :
    (Matrix.of fun i j => (K i j)^r).PosSemidef := by
  induction r with
  | zero =>
    convert outer (fun _ : Fin n => (1 : ℝ)) using 1
    ext i j
    simp [vecMulVec_apply]
  | succ r ih =>
    convert ih.hadamard h using 1
    ext i j
    simp [hadamard_apply, pow_succ]

theorem entry_exp {K : M} (h : K.PosSemidef) :
    (Matrix.of fun i j => Real.exp (K i j)).PosSemidef := by
  let f : ℕ → M := fun r => ((r.factorial : ℝ)⁻¹) • (Matrix.of fun i j => (K i j)^r)
  have hf : ∀ r, (f r).PosSemidef := fun r => (power h r).smul (by positivity : 0 ≤ (r.factorial : ℝ)⁻¹)
  suffices hsum : HasSum f (Matrix.of fun i j => Real.exp (K i j)) from
    PosSemidef.of_hasSum hsum hf
  rw [Matrix.hasSum_iff]
  intro i j
  simpa only [f, Matrix.smul_apply, smul_eq_mul, of_apply, div_eq_mul_inv, Real.exp_eq_exp_ℝ, mul_comm]
    using NormedSpace.expSeries_div_hasSum_exp (K i j)

/-- A scaled exponential of a Gram matrix is a covariance for arbitrary diagonal offsets. -/
theorem scaled_exp {K : M} (h : K.PosSemidef) (d : Fin n → ℝ) :
    (Matrix.of fun i j => Real.exp (K i j + d i + d j)).PosSemidef := by
  convert (entry_exp h).hadamard (outer fun i => Real.exp (d i)) using 1
  ext i j
  simp [hadamard_apply, vecMulVec_apply, Real.exp_add, mul_assoc]

/-- The minimum of two ages counts common elapsed hours. -/
def clockGram (age : Fin n → ℕ) (limit : ℕ) : M :=
  ∑ k ∈ Finset.range limit, vecMulVec
    (fun i => if k < age i then (1 : ℝ) else 0)
    (fun i => if k < age i then (1 : ℝ) else 0)

theorem clock_entry (age : Fin n → ℕ) (limit : ℕ) (h : ∀ i, age i ≤ limit) (i j : Fin n) :
    clockGram age limit i j = (min (age i) (age j) : ℕ) := by
  let m := min (age i) (age j)
  have eq : (Finset.range limit).filter (fun k => k < m) = Finset.range m := by
    ext k
    have le : m ≤ limit := (min_le_left _ _).trans (h i)
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  calc
    _ = ∑ k ∈ Finset.range limit, if k < m then (1 : ℝ) else 0 := by
      rw [clockGram, Matrix.sum_apply]
      apply Finset.sum_congr rfl
      intro k _
      simp only [vecMulVec_apply, m, lt_min_iff]
      split_ifs <;> simp_all
    _ = _ := by rw [← Finset.sum_filter, eq]; simp [m]

variable {d : ℕ}
def spatial (x : Fin n → Fin d → ℝ) : M := ∑ k, vecMulVec (fun i => x i k) (fun i => x i k)

/-- Covariance of the exact weather and age kernel in the station logbook. -/
def kernel (x : Fin n → Fin d → ℝ) (age : Fin n → ℕ) (rate amplitude : ℝ) : M :=
  Matrix.of fun i j => amplitude * Real.exp (-(∑ k, (x i k - x j k)^2)/2) *
    Real.exp (-rate * |(age i : ℝ) - age j|)

theorem covariance (x : Fin n → Fin d → ℝ) (age : Fin n → ℕ)
    {rate amplitude : ℝ} (hr : 0 ≤ rate) (ha : 0 ≤ amplitude)
    (limit : ℕ) (h : ∀ i, age i ≤ limit) : (kernel x age rate amplitude).PosSemidef := by
  have hs : (spatial x).PosSemidef := posSemidef_sum _ fun k _ => outer (fun i => x i k)
  have ht : (clockGram age limit).PosSemidef :=
    posSemidef_sum _ fun k _ => outer fun i => if k < age i then 1 else 0
  let offset := fun i => -(∑ k, (x i k)^2) / 2 - rate * age i
  have hp := scaled_exp (hs.add (ht.smul (by positivity : 0 ≤ 2 * rate))) offset
  convert hp.smul ha using 1
  ext i j
  have sq : (∑ k, (x i k - x j k)^2) =
      ∑ k, ((x i k)^2 - 2 * (x i k * x j k) + (x j k)^2) := by
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum] at sq
  have dist : |(age i : ℝ) - age j| =
      (age i : ℝ) + age j - 2 * ↑(min (age i) (age j)) := by
    rw [Nat.cast_min]
    rcases le_total (age i : ℝ) (age j : ℝ) with h₁ | h₁
    · rw [min_eq_left h₁, abs_of_nonpos (sub_nonpos.mpr h₁)]
      ring
    · rw [min_eq_right h₁, abs_of_nonneg (sub_nonneg.mpr h₁)]
      ring
  simp only [kernel, of_apply, Matrix.smul_apply, smul_eq_mul, Matrix.add_apply, spatial,
    Matrix.sum_apply, vecMulVec_apply, clock_entry age limit h, sq, dist, offset]
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

theorem with_noise {K : M} (h : K.PosSemidef) {noise : ℝ} (hn : 0 < noise) :
    (K + noise • (1 : M)).PosDef := by
  rw [add_comm]
  exact (PosDef.one.smul hn).add_posSemidef h

end
end WeatherKernel
