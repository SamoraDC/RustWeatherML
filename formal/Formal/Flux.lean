import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-!
The learned map is an integral of bounded rank-density slopes. Its inputs may
be unseen during training. The proof needs only the coefficient constraints.
-/
namespace Flux
open Finset
noncomputable section
variable {K : Type*} [Fintype K]

def ratio (A : K → ℕ → ℝ) (x : K → ℝ) (j : ℕ) := 1 + ∑ k, x k * A k j

/-- A uniform statement, not an empirical check on a grid of feature vectors. -/
theorem budget (A : K → ℕ → ℝ) (x b : K → ℝ) (j : ℕ)
    (row : ∀ k, |A k j| ≤ b k) (bounded : ∀ k, |x k| ≤ 1)
    (total : ∑ k, b k ≤ (9:ℝ)/10) :
    1/10 ≤ ratio A x j ∧ ratio A x j ≤ 19/10 := by
  have bound : |∑ k, x k * A k j| ≤ 9/10 := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum ?_).trans total)
    intro k _
    rw [abs_mul]
    exact (mul_le_mul_of_nonneg_right (bounded k) (abs_nonneg _)).trans
      (by rw [one_mul]; exact row k)
  unfold ratio
  constructor <;> linarith [(abs_le.mp bound).1,(abs_le.mp bound).2]

theorem conserve (A : K → ℕ → ℝ) (x : K → ℝ) (n : ℕ)
    (mass : ∀ k, ∑ j ∈ range n, A k j = 0) :
    ∑ j ∈ range n, ratio A x j = (n : ℝ) := by
  unfold ratio
  rw [sum_add_distrib, sum_comm (s := range n) (t := univ)]
  simp [← mul_sum, mass]

/-- Length already traversed through the cell [left,right]. -/
def piece (left right u : ℝ) := min u right - min u left
def cut (n j : ℕ) : ℝ := (j : ℝ) / (n : ℝ)
def used (n j : ℕ) (u : ℝ) := piece (cut n j) (cut n (j+1)) u
def cdf (n : ℕ) (d : ℕ → ℝ) (u : ℝ) := ∑ j ∈ range n, d j * used n j u

lemma inc {l r u v : ℝ} (ord : l ≤ r) (h : u ≤ v) :
    piece l r u ≤ piece l r v := by
  unfold piece
  rcases le_total l u with hu | hu
  · rw [min_eq_right hu, min_eq_right (hu.trans h)]
    linarith [min_le_min h (le_refl r)]
  · rw [min_eq_left hu,min_eq_left (hu.trans ord),sub_self]
    exact sub_nonneg.mpr (min_le_min le_rfl ord)

lemma boundary {n j : ℕ} (h : j ≤ n) : cut n j ≤ 1 := by
  unfold cut
  by_cases z : n = 0
  · simp [z]
  · have p : 0 < (n:ℝ) := by positivity
    apply (div_le_iff₀ p).2
    rw [one_mul]
    exact Nat.cast_le.mpr h

lemma telescope (z : ℕ → ℝ) (n : ℕ) :
    ∑ j ∈ range n, (z (j+1) - z j) = z n - z 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih]
    ring

lemma accumulated {n : ℕ} (hn : 0 < n) {u : ℝ} (hu : 0 ≤ u) (pu : u ≤ 1) :
    ∑ j ∈ range n, used n j u = u := by
  have h1 : cut n n = 1 := div_self (by positivity : (n:ℝ) ≠ 0)
  have h0 : cut n 0 = 0 := by simp [cut]
  change ∑ j ∈ range n, (min u (cut n (j+1)) - min u (cut n j)) = u
  rw [telescope (fun j => min u (cut n j)) n, h1, h0, min_eq_left pu, min_eq_right hu, sub_zero]

theorem endpoints {n : ℕ} (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n : ℝ)) :
    cdf n d 0 = 0 ∧ cdf n d 1 = 1 := by
  unfold cdf
  constructor
  · apply sum_eq_zero
    intro j _
    have h : ∀ m, 0 ≤ cut n m := by intro m; unfold cut; positivity
    simp [used,piece,min_eq_left (h _)]
  · calc
      _ = ∑ j ∈ range n, d j * (1 / (n:ℝ)) := by
        refine sum_congr rfl fun j hj => ?_
        have less := mem_range.mp hj
        unfold used piece
        rw [min_eq_right (boundary (show j+1 ≤ n from less)),
            min_eq_right (boundary less.le)]
        unfold cut
        push_cast
        ring
      _ = 1 := by
        rw [← sum_mul, mass, ← mul_div_assoc, mul_one]
        exact div_self (by positivity)

/-- Global secant bounds include pairs lying in different cells. -/
theorem slope {n : ℕ} (hn : 0 < n) (d : ℕ → ℝ)
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {u v : ℝ} (hu : 0 ≤ u) (h : u ≤ v) (hv : v ≤ 1) :
    (v-u)/10 ≤ cdf n d v - cdf n d u ∧
    cdf n d v - cdf n d u ≤ 19*(v-u)/10 := by
  let diff := fun j => used n j v - used n j u
  have pos : ∀ j, 0 ≤ diff j := by
    intro j
    apply sub_nonneg.mpr
    apply inc _ h
    unfold cut
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact Nat.cast_le.mpr (Nat.le_succ j)
  have full : ∑ j ∈ range n, diff j = v - u := by
    unfold diff
    rw [sum_sub_distrib, accumulated hn (hu.trans h) hv, accumulated hn hu (h.trans hv)]
  have ident : cdf n d v - cdf n d u = ∑ j ∈ range n, d j * diff j := by
    simp only [diff, mul_sub, sum_sub_distrib, cdf]
  rw [ident]
  have lo : ∑ j ∈ range n, (1/10)*diff j ≤ ∑ j ∈ range n, d j*diff j :=
    sum_le_sum fun j hj => mul_le_mul_of_nonneg_right (safe j hj).1 (pos j)
  have hi : ∑ j ∈ range n, d j*diff j ≤ ∑ j ∈ range n, (19/10)*diff j :=
    sum_le_sum fun j hj => mul_le_mul_of_nonneg_right (safe j hj).2 (pos j)
  rw [← mul_sum, full] at lo hi
  constructor <;> linarith

theorem strict {n : ℕ} (hn : 0 < n) (d : ℕ → ℝ)
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {u v : ℝ} (hu : 0 ≤ u) (h : u < v) (hv : v ≤ 1) :
    cdf n d u < cdf n d v := by linarith [(slope hn d safe hu h.le hv).1]

/-- If the empirical median needs more than this rank displacement, the
registered perturbation cannot supply it, whatever the training sample. -/
theorem median_limit {n : ℕ} (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n:ℝ))
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {u : ℝ} (hu : 0 ≤ u) (hv : u ≤ 1) (med : cdf n d u = 1/2) :
    5/19 ≤ u ∧ u ≤ 14/19 := by
  obtain ⟨z,o⟩ := endpoints hn d mass
  have a := (slope hn d safe le_rfl hu hv).2
  have b := (slope hn d safe hu hv le_rfl).2
  constructor <;> linarith

end
end Flux
