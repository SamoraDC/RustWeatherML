import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Deterministic checks behind Amendment 51v. All losses use the same scheduled
pairs. The statements do not entail independence of successive weeks,
coverage of a confidence interval or a probability of future improvement.
-/
namespace JointDecision
open Finset
noncomputable section

/-- Percent gain at a single station. r is the total baseline loss. -/
def pct (r c : ℝ) := 100 * (r - c) / r

/-- Clearing the denominator is safe only with a positive baseline. -/
theorem pass_iff {r c τ : ℝ} (hr : 0 < r) :
    τ ≤ pct r c ↔ 100*c ≤ (100-τ)*r := by
  unfold pct
  rw [le_div_iff₀ hr]
  constructor <;> intro h <;> linarith

/-- Exact robust test for a *single station* allowing an independent downward
movement of the reference and upward movement of the challenger. The worst
corner is attained. This does not assume that such changes are likely. -/
theorem pass_under_changes {r c dr dc τ : ℝ} (hr : dr < r) (ht : τ ≤ 100) :
    (∀ r' c', r-dr ≤ r' → c' ≤ c+dc → τ ≤ pct r' c') ↔
      (100-τ)*dr + 100*dc ≤ (100-τ)*r - 100*c := by
  constructor
  · intro h
    have q := (pass_iff (sub_pos.mpr hr)).mp (h (r-dr) (c+dc) le_rfl le_rfl)
    linarith
  · intro h r' c' hu hv
    apply (pass_iff (lt_of_lt_of_le (sub_pos.mpr hr) hu)).mpr
    have h' := mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr ht)
    linarith

/-- A station wins if even the worst admissible change clears the threshold.
The same argument can certify a mean with different per-city lower bounds. -/
theorem panel_lower {I : Type*} (s : Finset I) (r c floor : I → ℝ)
    (hr : ∀ i ∈ s, 0 < r i)
    (h : ∀ i ∈ s, 100*c i ≤ (100-floor i)*r i) :
    ∑ i ∈ s, floor i ≤ ∑ i ∈ s, pct (r i) (c i) :=
  sum_le_sum fun i hi => (pass_iff (hr i hi)).mpr (h i hi)

/-- Mean station percentages and the ratio of pooled losses can have opposite
signs. This example uses equal counts and positive losses throughout. -/
theorem pooling_reverses :
    (pct (1/2) (45/100) + pct (3/2) (158/100)) / 2 = 7/3 ∧
    pct (1/2+3/2) (45/100+158/100) = -(3/2) := by
  norm_num [pct]

variable {I : Type*}

/-- The weekly values displayed in the panel partition a single total.
They have a common station denominator, even in weeks with missing sensors. -/
theorem weekly_mean (s : Finset I) (r c : I → ℝ) (n : ℝ) (hn : 0 < n)
    (hr : 0 < ∑ j ∈ s, r j) :
    (∑ i ∈ s, n * (100 * (r i - c i) / (∑ j ∈ s, r j))) / n =
      pct (∑ i ∈ s, r i) (∑ i ∈ s, c i) := by
  unfold pct
  simp only [← mul_sum, div_eq_mul_inv, ← sum_mul, sum_sub_distrib]
  field_simp

/-- The influence contributions entering the standard error sum to zero. -/
theorem centered (s : Finset I) (r c : I → ℝ)
    (hr : 0 < ∑ j ∈ s, r j) :
    ∑ i ∈ s, (r i * (∑ j ∈ s, c j) / (∑ j ∈ s, r j) - c i) = 0 := by
  simp only [sum_sub_distrib, div_eq_mul_inv, ← sum_mul]
  field_simp
  ring

/-- A deleted week's exact change differs from its linearized influence.
The remaining denominator must be positive. -/
theorem remove_week {r c a b : ℝ} (hr : 0 < r) (ha : a < r) :
    pct (r-a) (c-b) - pct r c = 100*(r*b-c*a)/(r*(r-a)) := by
  have h := sub_pos.mpr ha
  unfold pct
  field_simp
  ring

/-- Winning in a week need not mean the overall relative gain falls without
it. Both values refer to one station, with exactly the same labels. -/
theorem deletion_can_help :
    pct 2 (19/10) > 0 ∧ pct (10-2) (7-19/10) > pct 10 7 := by
  norm_num [pct]

section Sets
variable [DecidableEq I]
theorem lower_bound (s t : Finset I) {n : ℕ} (hn : (s ∪ t).card ≤ n) :
    s.card + t.card ≤ n + (s ∩ t).card := by
  rw [← card_union_add_card_inter]
  exact Nat.add_le_add_right hn _

/-- The separate minima give only six common successes in the worst case. -/
theorem cities (s t : Finset I) (hn : (s ∪ t).card ≤ 14)
    (hs : 10 ≤ s.card) (ht : 10 ≤ t.card) : 6 ≤ (s ∩ t).card := by
  have h := lower_bound s t hn
  omega

theorem weeks (s t : Finset I) (hn : (s ∪ t).card ≤ 18)
    (hs : 12 ≤ s.card) (ht : 12 ≤ t.card) : 6 ≤ (s ∩ t).card := by
  have h := lower_bound s t hn
  omega

theorem city_witness :
    let s := range 10
    let t := (range 14) \ (range 4)
    s.card = 10 ∧ t.card = 10 ∧ (s ∪ t).card = 14 ∧ (s ∩ t).card = 6 := by
  decide

theorem week_witness :
    let s := range 12
    let t := (range 18) \ (range 6)
    s.card = 12 ∧ t.card = 12 ∧ (s ∪ t).card = 18 ∧ (s ∩ t).card = 6 := by
  decide
end Sets

end
end JointDecision
