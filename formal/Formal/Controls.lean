import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Why moving verification dates inside a group does not erase every signal.
All finite-sample identities. No distributional or exchangeability assumptions. -/
namespace Controls
open Finset
noncomputable section

def gain (y z : ℝ) := y^2 - (y-z)^2

theorem gain_eq (y z : ℝ) : gain y z = 2*y*z-z^2 := by unfold gain; ring

variable {I : Type*}

/-- One group. The same identity applies again to group means with multiplicity. -/
theorem within (s : Finset I) (y z : I → ℝ) (m n : ℝ)
    (hy : ∑ i ∈ s, (y i-m) = 0) (hz : ∑ i ∈ s, (z i-n) = 0) :
    ∑ i ∈ s, gain (y i) (z i) =
      (s.card:ℝ)*gain m n +
      2*(∑ i ∈ s, (y i-m)*(z i-n)) - ∑ i ∈ s, (z i-n)^2 := by
  have eq (i : I) : gain (y i) (z i) =
      gain m n + 2*((y i-m)*(z i-n)) - (z i-n)^2 +
      (2*n)*(y i-m) + (2*m-2*n)*(z i-n) := by unfold gain; ring
  simp only [eq, sum_add_distrib, sum_sub_distrib, ← mul_sum, hy, hz,
    sum_const, nsmul_eq_mul, mul_zero, add_zero]

/-- Crossed pairs with independent uniform indices preserve the two means,
and the squared deviations of the corrections, even without a single true pairing. -/
theorem crossed (s : Finset I) (y z : I → ℝ) (m n : ℝ)
    (hy : ∑ i ∈ s, (y i-m) = 0) (hz : ∑ i ∈ s, (z i-n) = 0) :
    ∑ i ∈ s, ∑ j ∈ s, gain (y i) (z j) =
      (s.card:ℝ)*((s.card:ℝ)*gain m n - ∑ j ∈ s, (z j-n)^2) := by
  have value : ∑ i ∈ s, y i = (s.card:ℝ)*m := by
    simpa [sum_sub_distrib,sub_eq_zero] using hy
  have eq (j : I) : ∑ i ∈ s, gain (y i) (z j) =
      (s.card:ℝ)*gain m (z j) := by
    simp only [gain_eq,sum_sub_distrib,← sum_mul,← mul_sum,value,sum_const,nsmul_eq_mul]
    ring
  have constant : ∑ _i ∈ s, (m-m) = 0 := by simp
  have total := within s (fun _ => m) z m n constant hz
  simp only [sub_self,zero_mul,sum_const_zero,mul_zero,add_zero] at total
  rw [sum_comm]
  simp only [eq,← mul_sum,total]

/-- A constant alone can yield positive gain after every permutation. -/
theorem constant_gain (a : ℝ) (h : a ≠ 0) : 0 < gain a a := by
  simpa [gain] using sq_pos_of_ne_zero h

end
end Controls
