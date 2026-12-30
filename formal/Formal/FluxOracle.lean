import Formal.Flux

/-!
An oracle for a balanced transfer. Characterization by a median threshold,
independent of the sorting implementation. Coordinates on the threshold may
take either sign, as long as their sum keeps the selected row balanced.
-/
namespace FluxOracle
open Finset
noncomputable section
variable {K J : Type*} [Fintype K] [Fintype J]

def work (a g : J → ℝ) := ∑ j, a j * g j
def variation (g : J → ℝ) (middle : ℝ) := ∑ j, |g j-middle|

lemma center (a g : J → ℝ) (middle : ℝ) (balanced : ∑ j, a j = 0) :
    work a g = ∑ j, a j * (g j-middle) := by
  simp only [work, mul_sub, sum_sub_distrib, ← sum_mul, balanced, zero_mul, sub_zero]

/-- Lower bound valid for any centered row and any centering constant. -/
theorem price (a g : J → ℝ) (middle b : ℝ)
    (balanced : ∑ j, a j = 0) (limit : ∀ j, |a j| ≤ b) :
    -(b*variation g middle) ≤ work a g := by
  rw [center a g middle balanced]
  unfold variation
  rw [mul_sum, ← sum_neg_distrib]
  apply sum_le_sum
  intro j _
  have h : |a j * (g j-middle)| ≤ b * |g j-middle| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (limit j) (abs_nonneg _)
  exact (abs_le.mp h).1

/-- One half is filled positively and the other half negatively, so the
negative of the dispersion about a median is achieved. -/
theorem balanced_choice (a g : J → ℝ) (middle b : ℝ)
    (balanced : ∑ j, a j = 0)
    (small : ∀ j, g j < middle → a j = b)
    (large : ∀ j, middle < g j → a j = -b) :
    work a g = -(b*variation g middle) := by
  rw [center a g middle balanced]
  unfold variation
  rw [mul_sum, ← sum_neg_distrib]
  apply sum_congr rfl
  intro j _
  rcases lt_trichotomy (g j) middle with hl | he | hr
  · rw [small j hl,abs_of_nonpos (sub_nonpos.mpr hl.le)]
    ring
  · simp [he]
  · rw [large j hr,abs_of_nonneg (sub_nonneg.mpr hr.le)]
    ring

theorem global_bound (a g : K → J → ℝ) (middle b : K → ℝ) (cap best : ℝ)
    (v : ∀ k, variation (g k) (middle k) ≤ best)
    (best0 : 0 ≤ best) (bounded : ∀ k, 0 ≤ b k) (hb : ∑ k, b k ≤ cap)
    (centered : ∀ k, ∑ j, a k j = 0) (allowed : ∀ k j, |a k j| ≤ b k) :
    -(cap*best) ≤ ∑ k, work (a k) (g k) := by
  calc
    _ ≤ -((∑ k,b k)*best) := neg_le_neg (mul_le_mul_of_nonneg_right hb best0)
    _ = ∑ k, -(b k*best) := by rw [sum_mul, sum_neg_distrib]
    _ ≤ _ := by
      refine sum_le_sum fun k _ => ?_
      exact (neg_le_neg (mul_le_mul_of_nonneg_left (v k) (bounded k))).trans
        (price (a k) (g k) (middle k) (b k) (centered k) (allowed k))

/-- The selected block is a minimizer among all admissible competitors.
The numerical sorting and coefficient tests supply the hypotheses. -/
theorem single_feature [DecidableEq K] (k₀ : K) (y : J → ℝ)
    (a g : K → J → ℝ) (middle b : K → ℝ) (cap : ℝ)
    (largest : ∀ k, variation (g k) (middle k) ≤ variation (g k₀) (middle k₀))
    (bounded : ∀ k, 0 ≤ b k) (hb : ∑ k, b k ≤ cap)
    (centered : ∀ k, ∑ j, a k j = 0) (allowed : ∀ k j, |a k j| ≤ b k)
    (zero : ∑ j, y j = 0)
    (small : ∀ j, g k₀ j < middle k₀ → y j = cap)
    (large : ∀ j, middle k₀ < g k₀ j → y j = -cap) :
    (∑ k, if k = k₀ then work y (g k) else 0) ≤ ∑ k, work (a k) (g k) := by
  simp only [sum_ite_eq' univ k₀, mem_univ, ite_true]
  rw [balanced_choice y (g k₀) (middle k₀) cap zero small large]
  apply global_bound a g middle b cap _ largest _ bounded hb centered allowed
  exact sum_nonneg fun _ _ => abs_nonneg _

/-- A convex combination stays within the same amplitude budget. -/
theorem update {a y b c step : ℝ} (ha : |a| ≤ b) (hy : |y| ≤ c)
    (hs : 0 ≤ step) (hu : step ≤ 1) :
    |a + step*(y-a)| ≤ (1-step)*b + step*c := by
  rw [show a + step*(y-a) = (1-step)*a + step*y by ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul,abs_mul,abs_of_nonneg hs,abs_of_nonneg (sub_nonneg.mpr hu)]
  exact add_le_add (mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr hu))
    (mul_le_mul_of_nonneg_left hy hs)

/-- The quadratic line search used by the solver. The constant part cancels. -/
def along (gap curvature t : ℝ) := curvature*t^2 - gap*t

theorem line_search {gap curvature t : ℝ} (hc : 0 < curvature) (hg : 0 ≤ gap)
    (ht : t ≤ 1) :
    let s := min 1 (gap/(2*curvature))
    0 ≤ s ∧ s ≤ 1 ∧ along gap curvature s ≤ along gap curvature t := by
  have pos : 0 < 2*curvature := by positivity
  refine ⟨le_min (by norm_num) (div_nonneg hg pos.le), min_le_left _ _, ?_⟩
  dsimp [along]
  rcases le_total 1 (gap/(2*curvature)) with le | ge
  · rw [min_eq_left le]
    have h : 2*curvature ≤ gap := by simpa using (le_div_iff₀ pos).mp le
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr ht),
       mul_nonneg hc.le (sq_nonneg (1-t))]
  · rw [min_eq_right ge]
    have h : 2*curvature*(gap/(2*curvature)) = gap := by field_simp
    nlinarith [mul_nonneg hc.le (sq_nonneg (t-gap/(2*curvature))),
      congrArg (fun u => u*t) h,congrArg (fun u => u*(gap/(2*curvature))) h]

end
end FluxOracle
