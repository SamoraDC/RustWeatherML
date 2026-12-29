import Formal.FluxFit
import Mathlib.Tactic

/-! Deterministic, two-sided sensitivity of a held-out quadratic loss to a
stopped *training* optimization. There is a single common optimum. The
evaluation observations are never used to update its weights. The factor
identities are assumptions about real matrices, not a rounding proof. -/
namespace StopImpact
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

def dot (a b : I → ℝ) := ∑ i, a i * b i

def left (L : I → I → ℝ) (z : I → ℝ) (i : I) := ∑ j, L i j * z j
def right (L : I → I → ℝ) (d : I → ℝ) (j : I) := ∑ i, L i j * d i

theorem swap (L : I → I → ℝ) (z d : I → ℝ) :
    dot (left L z) d = dot z (right L d) := by
  simp only [dot, left, right, sum_mul, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro i _
  ring

/-- Expand along the feasible segment from the exact training optimum
toward the stopped iterate. G = gradient at the stopped point dotted with
(stopped - exact), q is the quadratic part on the same difference. -/
theorem training {G q gap : ℝ} (hq : 0 ≤ q) (oracle : G ≤ gap)
    (opt : ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      -G + q ≤ -(1-t)*G + (1-t)^2*q) :
    2*q ≤ G ∧ G ≤ gap := by
  have h : 0 ≤ G - 2*q := FluxFit.outward hq (by
    intro t lo hi
    nlinarith [opt t lo hi])
  exact ⟨by linarith, oracle⟩

def cert (u v : I → ℝ) (gap μ : ℝ) : ℝ :=
  μ*gap + (∑ j, (u j - μ*v j)^2)/4

theorem expanded (u v : I → ℝ) (gap μ : ℝ) :
    cert u v gap μ = μ*gap + (dot u u - 2*μ*dot u v + μ^2*dot v v)/4 := by
  unfold cert dot
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  congr 2
  apply sum_congr rfl
  intro i _
  ring

/-- Exact slack, also valid at equality. For s = +1 the left side
uses the gain in evaluation loss, for s = -1 its opposite. The factors
solve L u = s h + a g, L v = g. The curvature assumption is the
factorization evaluated on the common parameter difference d. -/
theorem identity (L : I → I → ℝ) (d g h u v : I → ℝ)
    (s a μ q r gap : ℝ)
    (hu : ∀ i, left L u i = s*h i + a*g i)
    (hv : left L v = g)
    (factor : dot (right L d) (right L d) = 2*a*q + s*r) :
    cert u v gap μ - s * (dot h d - r) =
      a * (dot g d - 2*q) + μ * (gap - dot g d) +
      (∑ j, ((u j - μ*v j)/2 - right L d j)^2) := by
  have su : dot u (right L d) = s*dot h d + a*dot g d := by
    rw [← swap]
    simp only [dot, hu, add_mul, mul_assoc, sum_add_distrib, ← mul_sum]
  have sv : dot v (right L d) = dot g d := by rw [← swap, hv]
  have square : (∑ j, ((u j - μ*v j)/2 - right L d j)^2) =
      (∑ j, (u j - μ*v j)^2)/4 - dot u (right L d) +
       μ*dot v (right L d) + dot (right L d) (right L d) := by
    unfold dot
    rw [sum_div, mul_sum, ← sum_sub_distrib, ← sum_add_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    ring
  rw [square, factor, su, sv]
  unfold cert
  ring

theorem signed_bound (L : I → I → ℝ) (d g h u v : I → ℝ)
    (s a μ q r gap : ℝ)
    (ha : 0 ≤ a) (hm : 0 ≤ μ) (training_gate : 2*q ≤ dot g d ∧ dot g d ≤ gap)
    (hu : ∀ i, left L u i = s*h i + a*g i) (hv : left L v = g)
    (factor : dot (right L d) (right L d) = 2*a*q + s*r) :
    s * (dot h d - r) ≤ cert u v gap μ := by
  apply sub_nonneg.mp
  rw [identity L d g h u v s a μ q r gap hu hv factor]
  exact add_nonneg (add_nonneg (mul_nonneg ha (sub_nonneg.mpr training_gate.1))
    (mul_nonneg hm (sub_nonneg.mpr training_gate.2))) (sum_nonneg fun _ _ => sq_nonneg _)

/-- The best nonnegative multiplier for the upper training gap. -/
theorem best_multiplier (u v : I → ℝ) (gap m : ℝ) (pos : 0 < dot v v) (hm : 0 ≤ m) :
    let t := max 0 ((dot u v - 2*gap) / dot v v)
    0 ≤ t ∧ cert u v gap t ≤ cert u v gap m := by
  refine ⟨le_max_left _ _, ?_⟩
  rw [expanded, expanded]
  rcases le_total (dot u v - 2*gap) 0 with h|h
  · rw [max_eq_left (div_nonpos_of_nonpos_of_nonneg h pos.le)]
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hm h, mul_nonneg (sq_nonneg m) pos.le]
  · rw [max_eq_right (div_nonneg h pos.le)]
    field_simp
    nlinarith [sq_nonneg (dot u v - 2*gap - m*dot v v)]

theorem zero_multiplier (u : I → ℝ) {gap m : ℝ} (hg : 0 ≤ gap) (hm : 0 ≤ m) :
    cert u (fun _ => 0) gap 0 ≤ cert u (fun _ => 0) gap m := by
  simp only [cert, mul_zero, zero_mul, sub_zero, zero_add]
  exact le_add_of_nonneg_left (mul_nonneg hm hg)

theorem threshold {current change lower upper cutoff : ℝ}
    (l : -change ≤ lower) (u : change ≤ upper) :
    (current + 100*upper < cutoff → current + 100*change < cutoff) ∧
    (cutoff ≤ current - 100*lower → cutoff ≤ current + 100*change) := by
  constructor <;> intro <;> linarith

end
end StopImpact
