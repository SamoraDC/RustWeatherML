import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Formal.Apprentice

/-!
# If the hypothesis is true, nothing linear does better

The generating hypothesis: stations answer the same weather through shared directions; station `s` differs by a
coefficient vector `d` drawn before any data, and every observed hour adds noise with its own variance. Only second
moments are assumed (no Gaussian law). Under this hypothesis the forecast of the apprentice has the smallest expected
squared error among ALL linear uses of the same past, including the old filter with any regressors and weights and the
global model that ignores the station's past, and the uncertainty it states equals its true expected squared error.
Nothing here says that the hypothesis holds for the real atmosphere: that is measured with data, not proved.
-/

open MeasureTheory Matrix

namespace MasterApprentice

/-- The generating hypothesis for `n` past hours of one station. -/
structure World (p n : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) where
  /-- directions of the past hours -/
  dir : Fin n → Fin p → ℝ
  /-- noise variance of each past hour -/
  noise : Fin n → ℝ
  noise_pos : ∀ i, 0 < noise i
  /-- how the station differs from the common behaviour -/
  d : Fin p → Ω → ℝ
  /-- noise of the past hours -/
  e : Fin n → Ω → ℝ
  d_mem : ∀ k, MemLp (d k) 2 μ
  e_mem : ∀ i, MemLp (e i) 2 μ
  d_cov : ∀ j k, ∫ ω, d j ω * d k ω ∂μ = if j = k then 1 else 0
  e_cov : ∀ i j, ∫ ω, e i ω * e j ω ∂μ = if i = j then noise i else 0
  de_cov : ∀ k i, ∫ ω, d k ω * e i ω ∂μ = 0

namespace World

variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

/-- Residual seen at past hour `i`. -/
def resid (i : Fin n) (ω : Ω) : ℝ := (∑ k, W.dir i k * W.d k ω) + W.e i ω

/-- What a perfect knowledge of the station would add to the baseline for weather `φ`. -/
def truth (φ : Fin p → ℝ) (ω : Ω) : ℝ := ∑ k, φ k * W.d k ω

/-- Expected squared error of the linear rule that weights the past residuals by `a`. -/
noncomputable def mse (a : Fin n → ℝ) (φ : Fin p → ℝ) : ℝ :=
  ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ

/-- The hours as the apprentice stores them: weight = 1 / noise variance. -/
noncomputable def hours (ω : Ω) : List (Obs p) :=
  List.ofFn fun i => ⟨W.dir i, (W.noise i)⁻¹, W.resid i ω⟩

/-- Memory of the apprentice after those hours. -/
noncomputable def memory (ω : Ω) : Memory p := (W.hours ω).foldl Memory.learn Memory.empty

/-- The weights that the apprentice implicitly gives to the past residuals. -/
noncomputable def best (φ : Fin p → ℝ) (i : Fin n) : ℝ :=
  (W.noise i)⁻¹ * (W.dir i ⬝ᵥ (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ)

/-- Exact expected squared error of any linear rule. -/
theorem mse_eq (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = (∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2) + ∑ i, W.noise i * a i ^ 2 := by
  sorry

/-- The correction of the apprentice is the linear rule `best`. -/
theorem apprentice_eq_best (φ : Fin p → ℝ) (ω : Ω) :
    φ ⬝ᵥ (W.memory ω).coef = ∑ i, W.best φ i * W.resid i ω := by
  sorry

/-- **Best linear use of the past**: no other weights have a smaller expected squared error. -/
theorem best_is_optimal (a : Fin n → ℝ) (φ : Fin p → ℝ) : W.mse (W.best φ) φ ≤ W.mse a φ := by
  sorry

/-- ... and any rule with other weights is strictly worse. -/
theorem best_is_unique {a : Fin n → ℝ} {φ : Fin p → ℝ} (h : a ≠ W.best φ) : W.mse (W.best φ) φ < W.mse a φ := by
  sorry

/-- **The stated uncertainty is the true one.** -/
theorem stated_uncertainty_is_true (φ : Fin p → ℝ) (ω : Ω) : W.mse (W.best φ) φ = (W.memory ω).share φ := by
  sorry

/-- Never worse than the global model, which ignores the station's past. -/
theorem le_global_model (φ : Fin p → ℝ) (ω : Ω) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤ ∫ ω, (0 - W.truth φ ω) ^ 2 ∂μ := by
  sorry

/-- Never worse than the old hierarchical filter, whatever its `q` regressors `ψ`, their values `ψ₀` now, its weights
`v` and its prior covariance `C` were. -/
theorem le_old_filter {q : ℕ} (ψ : Fin n → Fin q → ℝ) (ψ₀ : Fin q → ℝ) (v : Fin n → ℝ)
    (C : Matrix (Fin q) (Fin q) ℝ) (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤
    ∫ ω, (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ (∑ i, (v i * W.resid i ω) • ψ i) - W.truth φ ω) ^ 2 ∂μ := by
  sorry

end World

end MasterApprentice
