import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic

open MeasureTheory Finset

namespace Evidence

structure Case where
  old : ℝ
  new : ℝ
  obs : ℝ

noncomputable def disagreement (day : List Case) : ℝ := (day.map fun k => |k.old - k.new|).sum / day.length

noncomputable def gain (c : ℝ) (day : List Case) : ℝ :=
  (day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum / day.length / max c (disagreement day)

/-- The gain of a day is always between -1 and 1, whatever is observed. -/
theorem gain_bounded {c : ℝ} (hc : 0 < c) (day : List Case) : |gain c day| ≤ 1 := by
  -- case by case, the two errors differ by at most the distance between the two forecasts
  have h : |(day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum| ≤
      (day.map fun k => |k.old - k.new|).sum := by
    induction day with
    | nil => simp
    | cons k day ih =>
      simp only [List.map_cons, List.sum_cons]
      refine (abs_add_le _ _).trans (add_le_add ?_ ih)
      simpa using abs_abs_sub_abs_le_abs_sub (k.old - k.obs) (k.new - k.obs)
  have hmax : 0 < max c (disagreement day) := lt_max_of_lt_left hc
  rw [gain, abs_div, abs_of_pos hmax, div_le_one hmax, abs_div, Nat.abs_cast]
  exact (div_le_div_of_nonneg_right h day.length.cast_nonneg).trans (le_max_right _ _)

noncomputable def price (l : ℝ) : ℝ := -Real.log (1 - l) - l

/-- The elementary inequality behind the method. -/
theorem exp_le_one_add {l x : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) (hx : -1 ≤ x) :
    Real.exp (l * x - price l * x ^ 2) ≤ 1 + l * x := by
  have hpos : ∀ s ∈ Set.Icc 0 l, 0 < 1 - s ∧ 0 < 1 + s * x := fun s hs =>
    ⟨by linarith [hs.2], by nlinarith [hs.1, hs.2]⟩
  -- for a fixed `x`, the gap between the logarithms of the two sides grows with the bet, starting from 0
  let gap : ℝ → ℝ := fun s => Real.log (1 + s * x) - (s * x - price s * x ^ 2)
  have hd : ∀ s ∈ Set.Icc 0 l, HasDerivAt gap (s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + s * x))) s := by
    intro s hs
    obtain ⟨h1, h2⟩ := hpos s hs
    have hsx : HasDerivAt (fun s => s * x) x s := by simpa using (hasDerivAt_id s).mul_const x
    have hprice := (((hasDerivAt_id s).const_sub 1).log h1.ne').neg.sub (hasDerivAt_id s)
    refine (((hsx.const_add 1).log h2.ne').sub (hsx.sub (hprice.mul_const (x ^ 2)))).congr_deriv ?_
    simp only [id]
    field_simp
    ring
  have hmono : MonotoneOn gap (Set.Icc 0 l) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 l)
    (fun s hs => (hd s hs).continuousAt.continuousWithinAt)
    (fun s hs => (hd s (interior_subset hs)).hasDerivWithinAt) fun s hs => by
      obtain ⟨h1, h2⟩ := hpos s (interior_subset hs)
      have : 0 ≤ 1 + x := by linarith
      positivity
  have h := hmono ⟨le_rfl, hl0⟩ ⟨hl0, le_rfl⟩ hl0
  simp only [gap, price, zero_mul, add_zero, sub_zero, Real.log_one, neg_zero, sub_self, sub_nonneg] at h
  exact (Real.le_log_iff_exp_le (hpos l ⟨hl0, le_rfl⟩).2).1 h

end Evidence
