import Mathlib.Probability.UniformOn
import Formal.Coverage
import Formal.Optimality

/-!
# What the theorems do not say

Every theorem here is a proved example against a tempting reading of another file. No text of the project may promise
one of these readings.
-/

open MeasureTheory Matrix ProbabilityTheory

namespace Limits

/-! ## Station -/

section Station

open MasterApprentice MasterApprentice.Memory

/-- No forecast is safe: whatever the memory has learned, some observation is as far from the forecast as you like. -/
theorem any_error_is_possible {p : ℕ} (m : Memory p) (f : ℝ) (φ : Fin p → ℝ) (C : ℝ) :
    ∃ y, C ≤ |m.forecast f φ - y| :=
  ⟨m.forecast f φ - C, by simpa using le_abs_self C⟩

/-- An outlier can hurt: one reading that is wrong by `r`, learned with weight `v`, moves the next forecast for the same
weather by `r v / (1 + v)`, without any limit on `r`. -/
theorem outlier (f r : ℝ) {v : ℝ} (hv : 0 ≤ v) :
    ((empty : Memory 1).learn ⟨1, v, r⟩).forecast f 1 = f + r * (v / (1 + v)) := by
  have h : 1 + v ≠ 0 := by positivity
  simp [forecast, coef, learn, empty, mulVec, dotProduct, vecMulVec]
  field_simp

/-- More data can hurt: at a station that behaves exactly like the master, one wrong reading lowers the share and raises
the error, which was zero. -/
theorem more_data_can_hurt (f : ℝ) {r v : ℝ} (hr : r ≠ 0) (hv : 0 < v) :
    ((empty : Memory 1).learn ⟨1, v, r⟩).share 1 < (empty : Memory 1).share 1 ∧
      |(empty : Memory 1).forecast f 1 - f| = 0 ∧ 0 < |((empty : Memory 1).learn ⟨1, v, r⟩).forecast f 1 - f| := by
  refine ⟨?_, by simp [forecast, coef, empty], ?_⟩
  · simp [share, learn, empty, mulVec, dotProduct, vecMulVec]
    exact inv_lt_one_of_one_lt₀ (by linarith)
  · rw [outlier f r hv.le, add_sub_cancel_left]
    positivity

/-- The next day can be worse: after a day without data, a memory that keeps half of its weight goes from a share of 1/2
to a share of 2/3. -/
theorem next_day_can_be_worse :
    (⟨1, 0⟩ : Memory 1).share 1 = 1 / 2 ∧ ((⟨1, 0⟩ : Memory 1).day (1 / 2) []).share 1 = 2 / 3 := by
  constructor <;> simp [share, day, fade, dotProduct, mulVec] <;> norm_num

/-- A small world for the next examples: one past hour, a station that adds 1 or -1 and a noise that adds 2 or -2, all
four cases equally likely. -/
noncomputable def coins : World 1 1 (uniformOn (Set.univ : Set (Bool × Bool))) where
  dir _ _ := 1
  noise _ := 4
  noise_pos _ := by norm_num
  d _ ω := if ω.1 then 1 else -1
  e _ ω := if ω.2 then 2 else -2
  d_mem _ := .of_discrete
  e_mem _ := .of_discrete
  d_cov j k := by
    rw [integral_fintype .of_finite]
    simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ, Subsingleton.elim j k]
    norm_num
  e_cov i j := by
    rw [integral_fintype .of_finite]
    simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ, Subsingleton.elim i j]
    norm_num
  de_cov _ _ := by
    rw [integral_fintype .of_finite]
    simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ]

/-- Auxiliary: the best linear rule takes a fifth of the past residual. -/
lemma coins_best : coins.best 1 0 = 1 / 5 := by
  simp [World.best, coins, dotProduct, mulVec, vecMulVec]
  norm_num

/-- A rule that is not linear can win: in this world the best linear rule has an expected squared error of 4/5, and
another rule is always right. -/
theorem nonlinear_can_win :
    coins.mse (coins.best 1) 1 = 4 / 5 ∧ ∃ g : ℝ → ℝ, ∀ ω, g (coins.resid 0 ω) = coins.truth 1 ω := by
  constructor
  · rw [coins.mse_eq]
    simp [coins_best]
    simp [coins]
    norm_num
  · refine ⟨fun r => if r = 3 ∨ r = -1 then 1 else -1, ?_⟩
    rintro ⟨a, b⟩
    cases a <;> cases b <;> norm_num [World.resid, World.truth, coins]

/-- The correction can be worse than no correction in some case, although it is not worse on average. -/
theorem worse_in_some_case :
    ∃ ω, (0 - coins.truth 1 ω) ^ 2 < (1 ⬝ᵥ (coins.memory ω).coef - coins.truth 1 ω) ^ 2 := by
  refine ⟨(true, false), ?_⟩
  rw [coins.apprentice_eq_best]
  simp [coins_best]
  norm_num [World.resid, World.truth, coins]

/-- A constant can win when the mean is not zero: if every station is above the master by 1 and nothing was measured
yet, adding 1 is right and the best linear rule is not. -/
theorem offset_can_win : ∃ W : World 1 0 (Measure.dirac ()),
    ∫ ω, (1 + (∑ i, (0 : Fin 0 → ℝ) i * W.resid i ω) - W.truth 1 ω) ^ 2 ∂(Measure.dirac ()) < W.mse (W.best 1) 1 := by
  refine ⟨⟨fun i => i.elim0, fun i => i.elim0, fun i => i.elim0, fun _ _ => 1, fun i => i.elim0, fun _ => memLp_const 1,
    fun i => i.elim0, fun j k => by simp [Subsingleton.elim j k], fun i => i.elim0, fun _ i => i.elim0⟩, ?_⟩
  simp [World.truth, World.mse]

/-- `n` past hours of weight `v`, all in the same direction, with residuals `r`. -/
noncomputable def sameDirection {n : ℕ} (v : ℝ) (r : Fin n → ℝ) : Memory 1 :=
  (List.ofFn fun i => (⟨1, v, r i⟩ : Obs 1)).foldl learn empty

/-- Auxiliary: what this memory holds. -/
lemma sameDirection_eq {n : ℕ} (v : ℝ) (r : Fin n → ℝ) :
    sameDirection v r = ⟨of fun _ _ => n * v, fun _ => v * ∑ i, r i⟩ := by
  rw [sameDirection, foldl_learn]
  refine congrArg₂ Memory.mk ?_ ?_
  · ext i j
    simp [MasterApprentice.gram, empty, List.map_ofFn, Function.comp_def, vecMulVec]
    ring
  · ext i
    simp [rhs, empty, List.map_ofFn, List.sum_ofFn, Function.comp_def, Finset.mul_sum]

/-- Auxiliary: expected square of a combination of variables that may be correlated. -/
lemma integral_sq_sum_cov {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [Fintype ι] {X : ι → Ω → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (c : ι → ℝ) :
    ∫ ω, (∑ i, c i * X i ω) ^ 2 ∂μ = ∑ i, ∑ j, c i * c j * ∫ ω, X i ω * X j ω ∂μ := by
  have hint : ∀ i j, Integrable (fun ω => c i * c j * (X i ω * X j ω)) μ := fun i j =>
    ((hX i).integrable_mul (hX j)).const_mul _
  have hsq : ∀ ω, (∑ i, c i * X i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (X i ω * X j ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hsq]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => hint i j]
  simp only [integral_const_mul]

/-- Correlated hours make the share wrong: for `n` hours of weight `v` in the same direction, whose noise covariances
add up to `C`, the expected squared error of the correction is the share plus `v (v C - n) / (1 + n v)²`.

`C = n` when the hours are independent with variance one. When they are positively correlated `C > n`, and the share is
too small for `v = 1`, the weight of `World`: the error is 24 % larger than the share for two hours with correlation
0.36, and about `C / n` times the share for a long past. The share is right for `v = n / C` and too large below that, so
smaller weights can make up for the correlation. Which weight is right for real errors is a question for the data. -/
theorem correlated_hours {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n : ℕ} {d : Ω → ℝ} {e : Fin n → Ω → ℝ}
    {v C : ℝ} (hv : 0 ≤ v) (hd : MemLp d 2 μ) (he : ∀ i, MemLp (e i) 2 μ) (hdd : ∫ ω, d ω * d ω ∂μ = 1)
    (hde : ∀ i, ∫ ω, d ω * e i ω ∂μ = 0) (hC : ∑ i, ∑ j, ∫ ω, e i ω * e j ω ∂μ = C) (ω₀ : Ω) :
    ∫ ω, (1 ⬝ᵥ (sameDirection v fun i => d ω + e i ω).coef - d ω) ^ 2 ∂μ =
      (sameDirection v fun i => d ω₀ + e i ω₀).share 1 + v * (v * C - n) / (1 + n * v) ^ 2 := by
  have hpos : 1 + n * v ≠ 0 := by positivity
  -- the error is a combination of the station `d` and the noises
  have h := integral_sq_sum_cov (μ := μ) (X := fun k : Option (Fin n) => k.elim d e)
    (by rintro (_ | i) <;> simp [hd, he]) fun k => k.elim (-1 / (1 + n * v)) fun _ => v / (1 + n * v)
  simp only [Fintype.sum_option, Option.elim_none, Option.elim_some, hdd, hde, mul_comm (e _ _) (d _), mul_zero,
    Finset.sum_const_zero, add_zero, zero_add, ← Finset.mul_sum, hC] at h
  have hE : ∀ ω, 1 ⬝ᵥ (sameDirection v fun i => d ω + e i ω).coef - d ω =
      -1 / (1 + n * v) * d ω + v / (1 + n * v) * ∑ i, e i ω := fun ω => by
    simp [sameDirection_eq, coef, mulVec, dotProduct, Finset.sum_add_distrib]
    field_simp
    ring
  simp_rw [hE, h]
  simp [sameDirection_eq, share, mulVec, dotProduct]
  field_simp
  ring

/-- The last example is not empty: two such hours exist for every correlation `ρ` between -1 and 1. -/
theorem correlated_hours_exist {ρ : ℝ} (hρ : ρ ^ 2 ≤ 1) :
    ∃ (d : Bool × Bool × Bool → ℝ) (e : Fin 2 → Bool × Bool × Bool → ℝ),
      ∫ ω, d ω * d ω ∂(uniformOn Set.univ) = 1 ∧ (∀ i, ∫ ω, d ω * e i ω ∂(uniformOn Set.univ) = 0) ∧
      ∀ i j, ∫ ω, e i ω * e j ω ∂(uniformOn Set.univ) = if i = j then 1 else ρ := by
  have hs : √(1 - ρ ^ 2) ^ 2 = 1 - ρ ^ 2 := Real.sq_sqrt (by linarith)
  let s : Bool → ℝ := fun b => if b then 1 else -1
  refine ⟨fun ω => s ω.1, ![fun ω => s ω.2.1, fun ω => ρ * s ω.2.1 + √(1 - ρ ^ 2) * s ω.2.2], ?_, ?_, ?_⟩
  · rw [integral_fintype .of_finite]
    simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ, s]
    norm_num
  · intro i
    rw [integral_fintype .of_finite]
    fin_cases i <;> simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ, s]
    ring
  · intro i j
    rw [integral_fintype .of_finite]
    fin_cases i <;> fin_cases j <;> simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ, s]
    · norm_num
    · ring
    · ring
    · linear_combination hs

/-- The first version of the program stated the variance `σ² (1 + share)`, which is the right one only when `σ² = 1` or
the share is zero. -/
theorem first_variance_iff {p : ℕ} (m : Memory p) (σ : ℝ) (φ : Fin p → ℝ) :
    σ ^ 2 * (1 + m.share φ) = m.variance σ φ ↔ σ ^ 2 = 1 ∨ m.share φ = 0 := by
  rw [variance, mul_add, mul_one, add_right_inj]
  constructor
  · intro h
    have h' : (σ ^ 2 - 1) * m.share φ = 0 := by linarith
    exact (mul_eq_zero.1 h').imp_left sub_eq_zero.1
  · rintro (h | h) <;> simp [h]

/-- That first version was too sure of itself whenever the noise was below one unit and the share was not zero. -/
theorem first_variance_too_small {p : ℕ} {m : Memory p} {σ : ℝ} {φ : Fin p → ℝ} (hσ : σ ^ 2 < 1) (hs : 0 < m.share φ) :
    σ ^ 2 * (1 + m.share φ) < m.variance σ φ := by
  rw [variance]
  nlinarith

end Station

/-! ## Average and ranges -/

/-- The average of two forecasts can lose to one of them. -/
theorem average_can_lose : ∃ a b y : ℝ, |a - y| < |(a + b) / 2 - y| := ⟨0, 2, 0, by norm_num⟩

/-- Easy rounds with score 0 and hard rounds with score 2, one after the other. -/
noncomputable def easyThenHard (t : ℕ) : ℝ := if Even t then 0 else 2

/-- The share of misses can be as promised while every hard round is missed: here the promise is 1/2, no easy round is
missed and all the hard ones are. -/
theorem all_misses_on_hard_rounds (k : ℕ) :
    Coverage.miss (Coverage.size 1 (1 / 2) 1 0 easyThenHard (2 * k)) (easyThenHard (2 * k)) = 0 ∧
      Coverage.miss (Coverage.size 1 (1 / 2) 1 0 easyThenHard (2 * k + 1)) (easyThenHard (2 * k + 1)) = 1 := by
  have heven : ∀ k, easyThenHard (2 * k) = 0 := fun k => by simp [easyThenHard]
  have hodd : ∀ k, easyThenHard (2 * k + 1) = 2 := fun k => by simp [easyThenHard]
  -- the size is 1 at easy rounds and 1/2 at hard ones
  have hstep : ∀ k, Coverage.size 1 (1 / 2) 1 0 easyThenHard (2 * k) = 1 →
      Coverage.size 1 (1 / 2) 1 0 easyThenHard (2 * k + 1) = 1 / 2 := fun k h => by
    rw [Coverage.size_succ, h]
    simp only [Nat.zero_le, ite_true, Nat.sub_zero, h, heven, Coverage.miss]
    norm_num
  have hsize : ∀ k, Coverage.size 1 (1 / 2) 1 0 easyThenHard (2 * k) = 1 := fun k => by
    induction k with
    | zero => simp [Coverage.size]
    | succ k ih =>
      rw [show 2 * (k + 1) = 2 * k + 1 + 1 by ring, Coverage.size_succ]
      simp only [Nat.zero_le, ite_true, Nat.sub_zero, hstep k ih, hodd, Coverage.miss]
      norm_num
  rw [hsize k, hstep k (hsize k), heven, hodd]
  constructor <;> norm_num [Coverage.miss]

end Limits
