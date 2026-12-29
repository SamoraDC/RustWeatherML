import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Closed calendar verification. Robustness is conditional on the registered weeks,
including their observation masks. This is not a probability bound on unseen regimes.
-/
namespace Calendar
noncomputable section
open Finset

variable {I : Type*} [Fintype I]

def mean (p gain : I → ℝ) := ∑ i, p i * gain i
def removed (p q : I → ℝ) := ∑ i, max (p i - q i) 0
def plane (p gain : I → ℝ) (m cap radius : ℝ) :=
  (∑ i, p i * min (gain i) cap) - (cap - m) * radius

/-- Total mass removed equals half the L1 distance for normalized calendars. -/
theorem tv_twice (p q : I → ℝ) (h : ∑ i, p i = ∑ i, q i) :
    2 * removed p q = ∑ i, |p i - q i| := by
  have zero : ∑ i, (p i - q i) = 0 := by rw [sum_sub_distrib, h, sub_self]
  calc
    2 * removed p q = ∑ i, (|p i - q i| + (p i - q i)) := by
      unfold removed
      rw [mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rcases le_total (p i - q i) 0 with hn | hp
      · rw [max_eq_right hn, abs_of_nonpos hn]
        ring
      · rw [max_eq_left hp, abs_of_nonneg hp]
        ring
    _ = _ := by rw [sum_add_distrib, zero, add_zero]

lemma cell {p q g m c : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hm : m ≤ g) :
    p * min g c - (c-m) * max (p-q) 0 ≤ q*g + (p-q)*m := by
  rcases le_total (p-q) 0 with hn | hn
  · rw [max_eq_right hn, mul_zero, sub_zero]
    nlinarith [mul_le_mul_of_nonneg_left (min_le_left g c) hp,
      mul_nonneg (neg_nonneg.mpr hn) (sub_nonneg.mpr hm)]
  · rw [max_eq_left hn]
    nlinarith [mul_le_mul_of_nonneg_left (min_le_right g c) hn,
      mul_le_mul_of_nonneg_left (min_le_left g c) hq]

/-- Any cut gives a lower bound, even without solving the minimization. -/
theorem bound (p q gain : I → ℝ) (m c r : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (same : ∑ i, p i = ∑ i, q i)
    (floor' : ∀ i, m ≤ gain i) (cut : m ≤ c) (near : removed p q ≤ r) :
    plane p gain m c r ≤ mean q gain := by
  have zero : ∑ i, (p i - q i)*m = 0 := by
    rw [← sum_mul, sum_sub_distrib, same, sub_self, zero_mul]
  have cells := sum_le_sum (s := univ) (fun i _ =>
    cell (c := c) (hp i) (hq i) (floor' i))
  rw [sum_sub_distrib, ← mul_sum, sum_add_distrib, zero, add_zero] at cells
  unfold mean plane
  exact (sub_le_sub_left (mul_le_mul_of_nonneg_left near (sub_nonneg.mpr cut)) _).trans cells

/-- A feasible reported witness reaching the plane is truly extremal. -/
theorem attained (p q gain : I → ℝ) (m c r : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (same : ∑ i, p i = ∑ i, q i) (near : removed p q ≤ r)
    (floor' : ∀ i, m ≤ gain i) (cut : m ≤ c)
    (tight : mean q gain = plane p gain m c r) :
    (∀ i, 0 ≤ q i) ∧ (∑ i, p i = ∑ i, q i) ∧ removed p q ≤ r ∧
    ∀ w : I → ℝ, (∀ i, 0 ≤ w i) → (∑ i, p i = ∑ i, w i) →
      removed p w ≤ r → mean q gain ≤ mean w gain := by
  refine ⟨hq, same, near, ?_⟩
  intro w hw total hwedge
  rw [tight]
  exact bound p w gain m c r hp hw total floor' cut hwedge

/-- Nonnegative verification weights also preserve the instrument lower bound. -/
theorem joint (q low realized : I → ℝ) (hq : ∀ i, 0 ≤ q i)
    (instrument : ∀ i, low i ≤ realized i) :
    mean q low ≤ mean q realized :=
  sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (instrument i) (hq i)

/-- A fallback alone can reward a forecaster for omitting a bad case. -/
def credit (reference : ℝ) (candidate : Option ℝ) := reference - candidate.getD reference

theorem fallback (reference : ℝ) : credit reference none = 0 := by
  simp [credit]

theorem omission {x y : ℝ} (h : x < y) : credit x (some y) < credit x none := by
  simp [credit, h]

theorem complete (creditLoss : I → ℝ) (candidate : I → Option ℝ)
    (allKeys : ∀ i, (candidate i).isSome) :
    ∃ issued : I → ℝ, (∀ i, candidate i = some (issued i)) ∧
      (∑ i, credit (creditLoss i) (candidate i)) =
      ∑ i, (creditLoss i - issued i) := by
  refine ⟨fun i => (candidate i).get (allKeys i), ?_, ?_⟩
  · intro i
    simp
  · refine sum_congr rfl fun i _ => ?_
    have a := allKeys i
    cases e : candidate i with
    | none => simp [e] at a
    | some v => simp [credit, e]

end
end Calendar
