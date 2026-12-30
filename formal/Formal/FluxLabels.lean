import Formal.FluxFit

/-!
Sensitivity of probability transfers to training-label corrections.
The design matrix, clocks, pilots, weights and admissible coefficients
are held fixed. The results start from nonnegative ordered increments of
the integrated hat functions and the quadratic risk. Real arithmetic only.
-/

namespace FluxLabels

open Finset
noncomputable section

variable {I K : Type*} [Fintype I] [Fintype K]

omit [Fintype I] in
/-- Each difference of suffix sums is a sum over a contiguous set of hats.
Here the set may even be arbitrary. -/
theorem segment (c C : I → ℝ) (s : Finset I) (hc : ∀ i, 0 ≤ c i)
    (h : ∀ i, c i ≤ C i) :
    0 ≤ ∑ i ∈ s, c i ∧ ∑ i ∈ s, c i ≤ ∑ i ∈ s, C i :=
  ⟨sum_nonneg fun i _ => hc i, sum_le_sum fun i _ => h i⟩

/-- The direction of a label revision controls the sign of every hat.
With v' intermediate between v and v₁, taking the endpoint suffices. -/
theorem endpoint (f : ℝ → ℝ) (mono : Monotone f) {v v' v₁ : ℝ}
    (intermediate : v ≤ v' ∧ v' ≤ v₁ ∨ v₁ ≤ v' ∧ v' ≤ v) :
    |f v' - f v| ≤ |f v₁ - f v| := by
  rcases intermediate with h|h
  · rw [abs_of_nonneg (sub_nonneg.mpr (mono h.1)),
        abs_of_nonneg (sub_nonneg.mpr (mono (h.1.trans h.2)))]
    linarith [mono h.2]
  · rw [abs_of_nonpos (sub_nonpos.mpr (mono h.2)),
        abs_of_nonpos (sub_nonpos.mpr (mono (h.1.trans h.2)))]
    linarith [mono h.1]

/-- The constant is a free choice because each profile conserves mass. -/
theorem center (d z : I → ℝ) (m : ℝ) (balanced : ∑ i, z i = 0) :
    ∑ i, (d i - m) * z i = ∑ i, d i * z i := by
  simp only [sub_mul, sum_sub_distrib, ← mul_sum, balanced, mul_zero, sub_zero]

/-- Express variance without assuming that the two means are equal. -/
theorem pair_energy (d : I → ℝ) (m : ℝ) (centered : ∑ i, (d i - m) = 0) :
    (∑ i, ∑ j, (d i - d j)^2) =
      2 * (Fintype.card I : ℝ) * ∑ i, (d i - m)^2 := by
  have expand (i j : I) : (d i - d j)^2 =
      (d i - m)^2 + (d j - m)^2 - (2 * (d i - m)) * (d j - m) := by ring
  simp_rw [expand]
  simp only [sum_sub_distrib, sum_add_distrib, ← mul_sum, centered, mul_zero,
    sum_const, card_univ, nsmul_eq_mul]
  ring

theorem variance [Nonempty I] (u v : I → ℝ) (a b : ℝ)
    (hu : ∑ i, (u i - a) = 0) (hv : ∑ i, (v i - b) = 0)
    (dom : ∀ i j, |u i - u j| ≤ |v i - v j|) :
    (∑ i, (u i - a)^2) ≤ ∑ i, (v i - b)^2 := by
  have e : (∑ i, ∑ j, (u i - u j)^2) ≤ ∑ i, ∑ j, (v i - v j)^2 := by
    apply sum_le_sum
    intro i _
    apply sum_le_sum
    intro j _
    simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (dom i j) 2
  rw [pair_energy u a hu, pair_energy v b hv] at e
  have h : 0 < (Fintype.card I : ℝ) := by exact_mod_cast Fintype.card_pos
  exact le_of_mul_le_mul_left e (by positivity)

theorem fixed_center (u v : I → ℝ) (anchor : I)
    (dom : ∀ i j, |u i - u j| ≤ |v i - v j|) :
    ∑ i, |u i - u anchor| ≤ ∑ i, |v i - v anchor| :=
  sum_le_sum fun i _ => dom i anchor

/-- Exact Euclidean product bound for the outer-product coefficient of a
single row. The factor J and normalizing weights are applied separately. -/
theorem coefficient (x : K → ℝ) (d : I → ℝ) (z : K → I → ℝ) :
    (∑ k, ∑ i, x k * d i * z k i)^2 ≤
    (∑ k, (x k)^2) * (∑ i, (d i)^2) * (∑ k, ∑ i, (z k i)^2) := by
  have each (k : K) : (∑ i, x k * d i * z k i)^2 ≤
      ((x k)^2 * ∑ i, (d i)^2) * ∑ i, (z k i)^2 := by
    rw [show ((x k)^2 * ∑ i, (d i)^2) = ∑ i, (x k)^2 * (d i)^2 by rw [mul_sum]]
    apply sum_sq_le_sum_mul_sum_of_sq_le_mul
    · intro i _
      positivity
    · intro i _
      positivity
    · intro i _
      simp only [mul_pow, le_refl]
  rw [sum_mul]
  apply sum_sq_le_sum_mul_sum_of_sq_le_mul
  · intro k _
    exact mul_nonneg (sq_nonneg _) (sum_nonneg fun i _ => sq_nonneg _)
  · intro k _
    exact sum_nonneg fun i _ => sq_nonneg _
  · exact fun k _ => each k

/-- Alternative bound from the sum of row budgets, valid also for large
displacements when the curvature-only bound is loose. -/
theorem budget (x : K → ℝ) (d : I → ℝ) (z : K → I → ℝ) (b : K → ℝ)
    {m B : ℝ} (hm : 0 ≤ m) (hx : ∀ k, |x k| ≤ m)
    (bound : ∀ k i, |z k i| ≤ b k)
    (total : ∑ k, b k ≤ 2*B) :
    |∑ k, ∑ i, x k * d i * z k i| ≤ m * (∑ i, |d i|) * (2*B) := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  apply le_trans _ (mul_le_mul_of_nonneg_left total (mul_nonneg hm
    (sum_nonneg fun i _ => abs_nonneg _)))
  rw [mul_sum]
  apply sum_le_sum
  intro k _
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [mul_sum, sum_mul]
  apply sum_le_sum
  intro i _
  rw [abs_mul, abs_mul]
  exact mul_le_mul (mul_le_mul_of_nonneg_right (hx k) (abs_nonneg _))
    (bound k i) (abs_nonneg _) (mul_nonneg hm (abs_nonneg _))

/-- Shared readings may move either up at every lead or down at every lead.
The choice between them occurs *after* summing a group's contributions. -/
theorem common_direction (up down change : I → ℝ)
    (h : (∀ i, |change i| ≤ up i) ∨ (∀ i, |change i| ≤ down i)) :
    |∑ i, change i| ≤ max (∑ i, up i) (∑ i, down i) := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rcases h with h|h
  · exact le_max_of_le_left (sum_le_sum fun i _ => h i)
  · exact le_max_of_le_right (sum_le_sum fun i _ => h i)

/-- A numerical warning: bounding one row instead of one measurement
can miss a joint move at all three leads. -/
theorem splitting_is_unsafe : max (max (1:ℝ) 1) 1 < |1+1+1| := by norm_num

/-- At A, g is the gradient along B-A. At B for the revised problem the
gradient in that direction is g + 2Q + 2d. Both optimizers may be inexact. -/
theorem displacement {q g d gap other a b : ℝ} (hq : 0 ≤ q)
    (first : -g ≤ gap) (second : g + 2*q + 2*d ≤ other)
    (ridge : |d| ≤ a * Real.sqrt q) (mass : |d| ≤ b)
    (hg : 0 ≤ gap + other) :
    q ≤ min (b+(gap+other)/2) (((a+Real.sqrt (a^2+2*(gap+other)))/2)^2) := by
  apply le_min
  · linarith [neg_le_abs d]
  have arg : 0 ≤ a^2+2*(gap+other) := by positivity
  have le : 2 * Real.sqrt q - a ≤ Real.sqrt (a^2 + 2 * (gap + other)) := by
    apply Real.le_sqrt_of_sq_le
    nlinarith [neg_le_abs d, Real.sq_sqrt hq]
  apply le_trans (le_of_eq (Real.sq_sqrt hq).symm)
  exact pow_le_pow_left₀ (Real.sqrt_nonneg _) (by linarith) 2

end
end FluxLabels
