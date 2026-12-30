import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Decision thresholds for ordered forecasts. These are in-sample identities
for fixed forecasts. They do not turn post-hoc preferences into new evidence. -/
namespace Thresholds
open MeasureTheory Finset
noncomputable section

/-- An event with threshold t is declared when the forecast exceeds t. -/
def elementary (a q y : ℝ) : ℝ → ℝ :=
  if q ≤ y then (Set.Ico q y).indicator (fun _ => a)
  else (Set.Ico y q).indicator (fun _ => 1-a)

def pin (a q y : ℝ) := max (q-y) 0 + a*(y-q)

theorem area (a q y : ℝ) : (∫ t, elementary a q y t) = pin a q y := by
  unfold elementary pin
  by_cases h : q ≤ y
  · rw [ite_eq_left h, integral_indicator_const _ measurableSet_Ico,
      Real.volume_real_Ico_of_le h, smul_eq_mul, max_eq_right (sub_nonpos.mpr h)]
    ring
  · have hy := le_of_not_ge h
    rw [ite_eq_right h, integral_indicator_const _ measurableSet_Ico,
      Real.volume_real_Ico_of_le hy, smul_eq_mul, max_eq_left (sub_nonneg.mpr hy)]
    ring

/-- Exact value on either side of a tied boundary. -/
theorem decision (a q y t : ℝ) :
    elementary a q y t =
      if y ≤ t ∧ t < q then 1-a else if q ≤ t ∧ t < y then a else 0 := by
  unfold elementary
  split
  · rename_i h
    have bad : ¬ (y ≤ t ∧ t < q) := fun p => (not_lt.mpr (h.trans p.1)) p.2
    simp only [Set.indicator_apply, Set.mem_Ico, ite_eq_right bad]
  · rename_i h
    have bad : ¬ (q ≤ t ∧ t < y) := fun p => h (p.1.trans p.2.le)
    simp only [Set.indicator_apply, Set.mem_Ico, ite_eq_right bad]

theorem middle (q y : ℝ) : 2 * pin (1/2) q y = |q-y| := by
  unfold pin
  rcases le_total q y with h|h
  · rw [abs_of_nonpos (sub_nonpos.mpr h), max_eq_right (sub_nonpos.mpr h)]
    ring
  · rw [abs_of_nonneg (sub_nonneg.mpr h), max_eq_left (sub_nonneg.mpr h)]
    ring

/-- a is one tail, half of the uncovered probability. -/
def interval (a l h y : ℝ) :=
  h-l+(max (l-y) 0 + max (y-h) 0)/a

theorem ends {a : ℝ} (ha : 0 < a) (l h y : ℝ) :
    pin a l y + pin (1-a) h y = a * interval a l h y := by
  unfold pin interval
  rw [mul_add a, mul_div_cancel₀ _ ha.ne']
  rcases le_total h y with e|e
  · rw [max_eq_right (sub_nonpos.mpr e),max_eq_left (sub_nonneg.mpr e)]
    ring
  · rw [max_eq_left (sub_nonneg.mpr e),max_eq_right (sub_nonpos.mpr e)]
    ring

theorem wis (l95 l80 q h80 h95 y : ℝ) :
    (2/5)*(pin (1/40) l95 y + pin (1/10) l80 y + pin (1/2) q y +
      pin (9/10) h80 y + pin (39/40) h95 y) =
    (|q-y|/2 + interval (1/10) l80 h80 y /10 +
      interval (1/40) l95 h95 y /40)/(5/2) := by
  have u := ends (a := 1/10) (by norm_num) l80 h80 y
  have v := ends (a := 1/40) (by norm_num) l95 h95 y
  rw [show (1:ℝ)-1/10 = 9/10 by norm_num] at u
  rw [show (1:ℝ)-1/40 = 39/40 by norm_num] at v
  linarith [middle q y]

/-- A signed area g includes segment width, group weights and the difference
of the two empirical mean elementary losses. K bounds the ratio of weights. -/
def worst (K g : ℝ) := if g < 0 then K else 1

theorem feasible {K : ℝ} (hk : 1 ≤ K) (g : ℝ) :
    1 ≤ worst K g ∧ worst K g ≤ K := by
  unfold worst
  split <;> simp [hk]

theorem lower {g K w : ℝ} (h : 1 ≤ w ∧ w ≤ K) :
    max g 0 - K * max (-g) 0 ≤ w * g := by
  rcases le_total g 0 with e|e
  · rw [max_eq_right e, max_eq_left (neg_nonneg.mpr e)]
    nlinarith [mul_le_mul_of_nonpos_right h.2 e]
  · rw [max_eq_left e, max_eq_right (neg_nonpos.mpr e)]
    nlinarith [mul_le_mul_of_nonneg_right h.1 e]

theorem attains (K g : ℝ) :
    worst K g * g = max g 0 - K * max (-g) 0 := by
  rcases lt_or_ge g 0 with e|e
  · rw [worst, ite_eq_left e, max_eq_right e.le, max_eq_left (neg_nonneg.mpr e.le)]
    ring
  · rw [worst, ite_eq_right (not_lt.mpr e), max_eq_left e, max_eq_right (neg_nonpos.mpr e)]
    ring

variable {I : Type*}
def plus (s : Finset I) (g : I → ℝ) := ∑ i ∈ s, max (g i) 0
def minus (s : Finset I) (g : I → ℝ) := ∑ i ∈ s, max (-g i) 0

theorem robust (s : Finset I) (g w : I → ℝ) (K : ℝ)
    (hw : ∀ i ∈ s, 1 ≤ w i ∧ w i ≤ K) :
    plus s g - K * minus s g ≤ ∑ i ∈ s, w i * g i := by
  unfold plus minus
  rw [mul_sum, ← sum_sub_distrib]
  exact sum_le_sum fun i h => lower (hw i h)

theorem sharp (s : Finset I) (g : I → ℝ) (K : ℝ) :
    ∑ i ∈ s, worst K (g i) * g i = plus s g - K * minus s g := by
  unfold plus minus
  simp only [attains, sum_sub_distrib, ← mul_sum]

theorem reversal (s : Finset I) (g : I → ℝ) {K : ℝ}
    (hk : 1 ≤ K) (loss : 0 < minus s g) :
    (∃ w : I → ℝ, (∀ i ∈ s, 1 ≤ w i ∧ w i ≤ K) ∧ ∑ i ∈ s, w i * g i ≤ 0) ↔
    plus s g / minus s g ≤ K := by
  rw [div_le_iff₀ loss]
  constructor
  · rintro ⟨w, bounds, cancels⟩
    linarith [robust s g w K bounds]
  · intro h
    refine ⟨fun i => worst K (g i), fun i _ => feasible hk (g i), ?_⟩
    rw [sharp]
    exact sub_nonpos.mpr h

theorem dominance (s : Finset I) (g w : I → ℝ) (K : ℝ)
    (hw : ∀ i ∈ s, 1 ≤ w i ∧ w i ≤ K)
    (win : 0 < plus s g) (safe : minus s g = 0) :
    0 < ∑ i ∈ s, w i * g i := by
  have h := robust s g w K hw
  rw [safe, mul_zero, sub_zero] at h
  exact win.trans_le h

/-- A lower MAE can coexist with an adverse threshold. -/
theorem possible :
    |(3:ℝ)-0| + |5-5| > |0-0| + |7-5| ∧
    elementary (1/2) 3 0 6 + elementary (1/2) 5 5 6 <
      elementary (1/2) 0 0 6 + elementary (1/2) 7 5 6 := by
  norm_num [decision]

end
end Thresholds
