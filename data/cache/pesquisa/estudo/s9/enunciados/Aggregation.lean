import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic

/-!
# The combined forecast is never far behind the best model

`K` models forecast every round; `x t k` is the forecast of model `k` and `y t` is what happened. Nothing is assumed
about `y`. The blend weights each model by `exp (-η * past total error)`. Its total absolute error exceeds that of the
best model by at most `log K / η + η / 8 * Σ spread²`, where `spread` is the disagreement between the models, which is
known when the forecast is issued.
-/

namespace Aggregation

variable {K : ℕ} [NeZero K]

/-- Total absolute error of model `k` before round `t`. -/
def total (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) (k : Fin K) : ℝ := ∑ s ∈ Finset.range t, |x s k - y s|

noncomputable def weight (η : ℝ) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) (k : Fin K) : ℝ :=
  Real.exp (-η * total x y t k)

/-- The forecast issued at round `t`; it uses only outcomes before `t`. -/
noncomputable def blend (η : ℝ) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) : ℝ :=
  (∑ k, weight η x y t k * x t k) / ∑ k, weight η x y t k

/-- Disagreement between the models at round `t`. -/
noncomputable def spread (x : ℕ → Fin K → ℝ) (t : ℕ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (x t) - Finset.univ.inf' Finset.univ_nonempty (x t)

/-- The blend looks only at the past. -/
theorem blend_causal (η : ℝ) (x : ℕ → Fin K → ℝ) {y y' : ℕ → ℝ} {t : ℕ} (h : ∀ s < t, y s = y' s) :
    blend η x y t = blend η x y' t := by
  sorry

/-- **Guarantee against every model, in any weather.** -/
theorem blend_regret {η : ℝ} (hη : 0 < η) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (T : ℕ) (k : Fin K) :
    ∑ t ∈ Finset.range T, |blend η x y t - y t| ≤
      ∑ t ∈ Finset.range T, |x t k - y t| + Real.log K / η + η / 8 * ∑ t ∈ Finset.range T, spread x t ^ 2 := by
  sorry

/-- With the learning rate matched to the horizon, the mean absolute error of the blend exceeds that of the best model
by at most `B * √(log K / (2 T))`, which vanishes as `T` grows. -/
theorem blend_mean_regret (hK : 1 < K) {B : ℝ} (hB : 0 < B) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) {T : ℕ} (hT : 0 < T)
    (hs : ∀ t < T, spread x t ≤ B) (k : Fin K) :
    (∑ t ∈ Finset.range T, |blend (Real.sqrt (8 * Real.log K / (T * B ^ 2))) x y t - y t|) / T ≤
      (∑ t ∈ Finset.range T, |x t k - y t|) / T + B * Real.sqrt (Real.log K / (2 * T)) := by
  sorry

/-- A plain average is never worse than the average error of its members. -/
theorem average_le (v : Fin K → ℝ) (y : ℝ) : |(∑ k, v k) / K - y| ≤ (∑ k, |v k - y|) / K := by
  sorry

end Aggregation
