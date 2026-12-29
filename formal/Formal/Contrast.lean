import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Temperature corrections robust to one source being removed

The extrema include the full prediction and the predictions without each source,
relative to the same anchor. Neither the anchor nor the unknown outcome is certified.
The results are over the reals. They do not establish floating-point equivalence.
-/

namespace ThermalContrast

/-- Closest shift to zero in the scenario interval, then clip to one degree. -/
noncomputable def adjust (l h : ℝ) : ℝ :=
  if 0 < l then min l 1 else if h < 0 then max h (-1) else 0

theorem abstains {l h : ℝ} (hl : l ≤ 0) (hh : 0 ≤ h) : adjust l h = 0 := by
  simp [adjust, not_lt.mpr hl, not_lt.mpr hh]

theorem capped (l h : ℝ) : -1 ≤ adjust l h ∧ adjust l h ≤ 1 := by
  unfold adjust
  split
  · exact ⟨le_min (by linarith) (by linarith), min_le_right ..⟩
  · split
    · exact ⟨le_max_right .., max_le (by linarith) (by linarith)⟩
    · constructor <;> linarith

/-- If the residual really lies between the scenarios, the correction has its sign
and cannot overshoot. This is a conditional statement, not a coverage assumption. -/
theorem bracket {l h e : ℝ} (hl : l ≤ e) (hh : e ≤ h) :
    (0 ≤ adjust l h ∧ adjust l h ≤ e) ∨ (e ≤ adjust l h ∧ adjust l h ≤ 0) := by
  unfold adjust
  split
  · exact Or.inl ⟨le_min (by linarith) (by linarith), (min_le_left ..).trans hl⟩
  · split
    · exact Or.inr ⟨hh.trans (le_max_left ..), max_le (by linarith) (by linarith)⟩
    · rcases le_total 0 e with he | he
      · exact Or.inl ⟨le_rfl, he⟩
      · exact Or.inr ⟨he, le_rfl⟩

theorem squared_gain {l h e : ℝ} (hl : l ≤ e) (hh : e ≤ h) :
    (e - adjust l h)^2 + (adjust l h)^2 ≤ e^2 := by
  rcases bracket hl hh with ⟨a,b⟩ | ⟨a,b⟩
  · nlinarith [mul_nonneg a (sub_nonneg.mpr b)]
  · nlinarith [mul_nonneg (neg_nonneg.mpr b) (sub_nonneg.mpr a)]

/-- Each individual deletion applies a second rule to a set containing its own
raw response x. Two protected responses on nested sets cannot have opposite
signs when their scenario sets share x, with the anchor unchanged. -/
theorem no_sign_flip {l h a b x : ℝ} (hl : l ≤ x) (hh : x ≤ h) (ha : a ≤ x) (hb : x ≤ b) :
    0 ≤ adjust l h * adjust a b := by
  rcases bracket hl hh with ⟨p,q⟩ | ⟨p,q⟩ <;> rcases bracket ha hb with ⟨r,s⟩ | ⟨r,s⟩
  · exact mul_nonneg p r
  · have : adjust l h = 0 := by linarith
    simp [this]
  · have : adjust a b = 0 := by linarith
    simp [this]
  · exact mul_nonneg_of_nonpos_of_nonpos q s

/-- A conservative pre-observation bound. If the bracketing fails by at most δ,
the squared gain is at least c² - 2 |c| δ. -/
theorem miss_by {l h x e δ : ℝ} (hl : l ≤ x) (hh : x ≤ h) (d : |e - x| ≤ δ) :
    (e - adjust l h)^2 + (adjust l h)^2 ≤ e^2 + 2 * |adjust l h| * δ := by
  obtain ⟨left, right⟩ := abs_le.mp d
  have gain := squared_gain hl hh
  rcases le_total 0 (adjust l h) with hc | hc
  · rw [abs_of_nonneg hc]
    nlinarith [mul_nonneg hc (sub_nonneg.mpr left)]
  · rw [abs_of_nonpos hc]
    nlinarith [mul_nonneg (neg_nonneg.mpr hc) (sub_nonneg.mpr right)]

/-- A counterexample to the assertion that agreement alone assures a better forecast. -/
theorem unanimity_can_hurt :
    ((-1 : ℝ) - adjust 1 2)^2 > (-1 : ℝ)^2 := by
  have h : adjust 1 2 = 1 := by simp [adjust]
  rw [h]
  linarith

/-- Twice the Huber loss at unit threshold, aligned with fit.rs. -/
noncomputable def rho (r : ℝ) := if |r| ≤ 1 then r^2 else 2 * |r| - 1

theorem surrogate_bound {s : ℝ} (hs : 1 ≤ s) (r : ℝ) :
    rho r ≤ r^2 / s + s - 1 := by
  have hp : 0 < s := by linarith
  rw [show r^2 / s + s - 1 = r^2 / s + (s - 1) by ring, ← sub_le_iff_le_add, le_div_iff₀ hp]
  unfold rho
  split
  · have h : r^2 ≤ 1 := by
      have hn := abs_nonneg r
      nlinarith [sq_abs r]
    nlinarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr h)]
  · nlinarith [sq_nonneg (s - |r|), sq_abs r]

theorem surrogate_tight (r : ℝ) :
    rho r = r^2 / (max 1 |r|) + max 1 |r| - 1 := by
  unfold rho
  split
  next hr =>
    rw [max_eq_left hr]
    ring
  next hr =>
    have hp : 1 < |r| := lt_of_not_ge hr
    rw [max_eq_right hp.le]
    have h : r^2 / |r| = |r| := by
      apply (div_eq_iff (show |r| ≠ 0 by linarith)).mpr
      rw [← pow_two, sq_abs]
    rw [h]
    ring

/-- A generic majorization step, also useful when a step is solved approximately.
Both the stability penalty and ridge must occur in both losses. -/
theorem risk_descends {old new surrogateOld surrogateNew : ℝ}
    (tight : old = surrogateOld) (bound : new ≤ surrogateNew)
    (step : surrogateNew ≤ surrogateOld) : new ≤ old := by linarith

end ThermalContrast
