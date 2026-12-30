import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic

set_option autoImplicit false
set_option relaxedAutoImplicit false


/-!
# How much better is the new model, really?

Two models forecast the same cases every day. This file turns the daily scores into a guaranteed lower bound for the
true advantage of the new model. Nothing is assumed about the weather, about independence between days or cities, or
about how many times the scoreboard is looked at: the bound holds at all times at once.

"True advantage of day `i`" means the gain expected from everything known before the observations of that day
(`μ[X i | ℱ i]`): it is what remains after removing luck.
-/

open MeasureTheory Finset

namespace Evidence

/-- One case of a day: the two forecasts and what happened. -/
structure Case where
  old : ℝ
  new : ℝ
  obs : ℝ

/-- Mean disagreement between the two models on one day. It is known before the observations. -/
noncomputable def disagreement (day : List Case) : ℝ := (day.map fun k => |k.old - k.new|).sum / day.length

/-- Mean reduction of the absolute error on one day, in units of `c` degrees
(of the disagreement itself on the rare days when the two models disagree by more than `c`). -/
noncomputable def gain (c : ℝ) (day : List Case) : ℝ :=
  (day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum / day.length / max c (disagreement day)

/-- The gain of a day is always between -1 and 1, whatever is observed. -/
theorem gain_bounded {c : ℝ} (hc : 0 < c) (day : List Case) : |gain c day| ≤ 1 := by
  sorry

/-- Price paid for the size of the bet `l`. -/
noncomputable def price (l : ℝ) : ℝ := -Real.log (1 - l) - l

/-- Guaranteed total advantage after `t` days, at error level `α`. -/
noncomputable def lowerBound (l α : ℝ) (x : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ i ∈ range t, x i - (Real.log (1 / α) + price l * ∑ i ∈ range t, x i ^ 2) / l

/-- The elementary inequality behind the method. -/
theorem exp_le_one_add {l x : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) (hx : -1 ≤ x) :
    Real.exp (l * x - price l * x ^ 2) ≤ 1 + l * x := by
  sorry

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- **Guaranteed advantage.** With probability at least `1 - α`, the true total advantage is above the bound at every
time `t` simultaneously. -/
theorem lowerBound_valid [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  sorry

/-- **False promotion is rare.** If the new model were never truly better so far, the bound would become positive, now
or on any later day, with probability at most `α`. -/
theorem false_promotion [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α)
    (hnull : ∀ t, ∀ᵐ ω ∂μ, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0) :
    μ {ω | ∃ t, 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  sorry

end Evidence

set_option pp.all true
set_option pp.maxSteps 1000000
set_option pp.deepTerms true
#check @Evidence.Case
#check @Evidence.Case.mk
#check @Evidence.disagreement
#check @Evidence.gain
#check @Evidence.price
#check @Evidence.lowerBound
#check @Evidence.gain_bounded
#check @Evidence.exp_le_one_add
#check @Evidence.lowerBound_valid
#check @Evidence.false_promotion
#print Evidence.Case
#print Evidence.disagreement
#print Evidence.gain
#print Evidence.price
#print Evidence.lowerBound
