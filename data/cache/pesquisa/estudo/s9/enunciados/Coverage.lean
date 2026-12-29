import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Prediction intervals that keep their promise in any climate

The interval is `forecast ± q t * scale`. After each outcome the size `q` grows a little on a miss and shrinks a
little on a hit. No assumption is made about the weather: `score` is an arbitrary sequence in `[0, B]`
(`score t = |observed - forecast| / scale`). The share of misses converges to the promised `α` at rate `1/T`.
-/

namespace Coverage

/-- 1 when the observation fell outside the interval. -/
noncomputable def miss (q s : ℝ) : ℝ := if q < s then 1 else 0

/-- Online interval size. `delay` = number of rounds before an outcome becomes known. -/
noncomputable def size (η α q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ) : ℕ → ℝ
  | 0 => q₀
  | t + 1 => size η α q₀ delay score t +
      (if delay ≤ t then η * (miss (size η α q₀ delay score (t - delay)) (score (t - delay)) - α) else 0)
termination_by t => t

/-- Without delay the size stays in a fixed band. -/
theorem size_mem {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (t : ℕ) :
    -(η * α) ≤ size η α q₀ 0 score t ∧ size η α q₀ 0 score t ≤ B + η * (1 - α) := by
  sorry

/-- **Coverage without assumptions.** After `T` rounds the observed miss rate differs from the promised `α` by at
most `(B + η) / (η T)`, for every sequence of outcomes, even if the climate or the models change. -/
theorem coverage {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) {T : ℕ} (hT : 0 < T) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ 0 score t) (score t)) / T - α| ≤ (B + η) / (η * T) := by
  sorry

/-- The same promise when each outcome becomes known only `delay` rounds later, as in production. -/
theorem coverage_delayed {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (delay : ℕ) {T : ℕ} (hT : 0 < T) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ delay score t) (score t)) / T - α| ≤
      (B + (delay + 1) * η) / (η * T) := by
  sorry

end Coverage
