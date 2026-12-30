import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import Mathlib.Tactic

/-!
# The combined forecast is never far behind the best model

`K` models forecast every round; `x t k` is the forecast of model `k` and `y t` is what happened. Nothing is assumed
about `y`. The blend weights each model by `exp (-η * past total error)`. Its total absolute error exceeds that of the
best model by at most `log K / η + η / 8 * Σ spread²`, where `spread` is the disagreement between the models, which is
known when the forecast is issued.
-/

namespace Aggregation

variable {K : ℕ} [NeZero K]

/-- Total absolute error of model `k` before round `t`. -/
def total (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) (k : Fin K) : ℝ := ∑ s ∈ Finset.range t, |x s k - y s|

noncomputable def weight (η : ℝ) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) (k : Fin K) : ℝ :=
  Real.exp (-η * total x y t k)

/-- The forecast issued at round `t`; it uses only outcomes before `t`. -/
noncomputable def blend (η : ℝ) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) : ℝ :=
  (∑ k, weight η x y t k * x t k) / ∑ k, weight η x y t k

/-- Disagreement between the models at round `t`. -/
noncomputable def spread (x : ℕ → Fin K → ℝ) (t : ℕ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (x t) - Finset.univ.inf' Finset.univ_nonempty (x t)

/-- The blend looks only at the past. -/
theorem blend_causal (η : ℝ) (x : ℕ → Fin K → ℝ) {y y' : ℕ → ℝ} {t : ℕ} (h : ∀ s < t, y s = y' s) :
    blend η x y t = blend η x y' t := by
  have ht (k : Fin K) : total x y t k = total x y' t k :=
    Finset.sum_congr rfl fun s hs => by rw [h s (Finset.mem_range.1 hs)]
  simp only [blend, weight, ht]

/-- Two forecasts of the same round never differ by more than the spread. -/
lemma abs_sub_le_spread (x : ℕ → Fin K → ℝ) (t : ℕ) (i j : Fin K) : |x t i - x t j| ≤ spread x t := by
  have hle k := Finset.le_sup' (x t) (Finset.mem_univ k)
  have hge k := Finset.inf'_le (x t) (Finset.mem_univ k)
  rw [abs_le, spread]
  constructor <;> linarith [hle i, hle j, hge i, hge j]

omit [NeZero K] in
/-- The error of a weighted average is at most the weighted average of the errors. -/
lemma abs_average_sub_le {p : Fin K → ℝ} (hp : ∀ k, 0 ≤ p k) (hp1 : ∑ k, p k = 1) (v : Fin K → ℝ) (y : ℝ) :
    |∑ k, p k * v k - y| ≤ ∑ k, p k * |v k - y| :=
  calc |∑ k, p k * v k - y| = |∑ k, p k * (v k - y)| := by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]
    _ ≤ ∑ k, |p k * (v k - y)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ k, p k * |v k - y| := by simp only [abs_mul, abs_of_nonneg (hp _)]

omit [NeZero K] in
/-- Hoeffding's lemma for a weighted average of numbers in `[a, b]`; the source of the constant `1 / 8`. -/
lemma average_exp_le {p z : Fin K → ℝ} (hp : ∀ k, 0 ≤ p k) (hp1 : ∑ k, p k = 1) {a b : ℝ}
    (hz : ∀ k, z k ∈ Set.Icc a b) (s : ℝ) :
    ∑ k, p k * Real.exp (s * z k) ≤ Real.exp (s * ∑ k, p k * z k + s ^ 2 / 8 * (b - a) ^ 2) := by
  -- read the weights as a probability on `Fin K`, where Mathlib has the lemma for the centred variable
  let q : PMF (Fin K) := PMF.ofFintype (fun k => ENNReal.ofReal (p k)) (by
    rw [← ENNReal.ofReal_sum_of_nonneg fun k _ => hp k, hp1, ENNReal.ofReal_one])
  have hq (f : Fin K → ℝ) : ∫ k, f k ∂q.toMeasure = ∑ k, p k * f k := by
    simp [PMF.integral_eq_sum, q, ENNReal.toReal_ofReal (hp _)]
  have h := (ProbabilityTheory.hasSubgaussianMGF_of_mem_Icc (μ := q.toMeasure)
    (measurable_of_finite z).aemeasurable (.of_forall hz)).mgf_le s
  simp only [ProbabilityTheory.mgf, hq] at h
  set m := ∑ k, p k * z k
  calc ∑ k, p k * Real.exp (s * z k) = Real.exp (s * m) * ∑ k, p k * Real.exp (s * (z k - m)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [mul_left_comm, ← Real.exp_add]
        ring_nf
    _ ≤ Real.exp (s * m) * Real.exp (s ^ 2 / 8 * (b - a) ^ 2) := by
        gcongr
        refine h.trans_eq (congrArg Real.exp ?_)
        simp [div_pow, sq_abs]
        ring
    _ = _ := (Real.exp_add _ _).symm

/-- One round: the total weight shrinks by the factor `exp (-η * error of the blend)`, up to the spread term. -/
lemma sum_weight_succ_le {η : ℝ} (hη : 0 < η) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) :
    ∑ k, weight η x y (t + 1) k ≤
      (∑ k, weight η x y t k) * Real.exp (-η * |blend η x y t - y t| + η ^ 2 / 8 * spread x t ^ 2) := by
  have hW : 0 < ∑ k, weight η x y t k := Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  set W := ∑ k, weight η x y t k with hWdef
  let p k := weight η x y t k / W
  have hp k : 0 ≤ p k := div_nonneg (Real.exp_pos _).le hW.le
  have hp1 : ∑ k, p k = 1 := by rw [← Finset.sum_div, div_self hW.ne']
  have hblend : blend η x y t = ∑ k, p k * x t k := by
    simp only [blend, ← hWdef, Finset.sum_div, p, div_mul_eq_mul_div]
  have hsucc k : weight η x y (t + 1) k = W * (p k * Real.exp (-η * |x t k - y t|)) := by
    rw [← mul_assoc, mul_div_cancel₀ _ hW.ne', weight, weight, ← Real.exp_add, total, total, Finset.sum_range_succ,
      mul_add]
  -- the errors of the round lie in an interval that starts at the smallest one and is as long as the spread
  obtain ⟨i, hi⟩ := Finite.exists_min fun k => |x t k - y t|
  have hz k : |x t k - y t| ∈ Set.Icc |x t i - y t| (|x t i - y t| + spread x t) := by
    have h := abs_sub_abs_le_abs_sub (x t k - y t) (x t i - y t)
    rw [sub_sub_sub_cancel_right] at h
    exact ⟨hi k, by linarith [abs_sub_le_spread x t k i]⟩
  simp only [hsucc, ← Finset.mul_sum]
  gcongr
  refine (average_exp_le hp hp1 hz (-η)).trans (Real.exp_le_exp.2 ?_)
  rw [add_sub_cancel_left, neg_sq, hblend]
  linarith [mul_le_mul_of_nonneg_left (abs_average_sub_le hp hp1 (x t) (y t)) hη.le]

/-- After `T` rounds the total weight, which starts at `K`, has shrunk by the factors of all rounds. -/
lemma sum_weight_le {η : ℝ} (hη : 0 < η) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (T : ℕ) :
    ∑ k, weight η x y T k ≤
      K * Real.exp (∑ t ∈ Finset.range T, (-η * |blend η x y t - y t| + η ^ 2 / 8 * spread x t ^ 2)) := by
  induction T with
  | zero => simp [weight, total]
  | succ T ih =>
    rw [Finset.sum_range_succ, Real.exp_add, ← mul_assoc]
    exact (sum_weight_succ_le hη x y T).trans (by gcongr)

/-- **Guarantee against every model, in any weather.** -/
theorem blend_regret {η : ℝ} (hη : 0 < η) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (T : ℕ) (k : Fin K) :
    ∑ t ∈ Finset.range T, |blend η x y t - y t| ≤
      ∑ t ∈ Finset.range T, |x t k - y t| + Real.log K / η + η / 8 * ∑ t ∈ Finset.range T, spread x t ^ 2 := by
  have hK : (0 : ℝ) < K := by exact_mod_cast NeZero.pos K
  -- the weight of model `k` alone is at most the total weight
  have h : Real.exp (-η * total x y T k) ≤ Real.exp (Real.log K +
      ∑ t ∈ Finset.range T, (-η * |blend η x y t - y t| + η ^ 2 / 8 * spread x t ^ 2)) := by
    rw [Real.exp_add, Real.exp_log hK]
    exact (Finset.single_le_sum (f := weight η x y T) (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ k)).trans
      (sum_weight_le hη x y T)
  rw [Real.exp_le_exp, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, total] at h
  have hlog : η * (Real.log K / η) = Real.log K := mul_div_cancel₀ _ hη.ne'
  refine le_of_mul_le_mul_left ?_ hη
  linear_combination h - hlog

/-- With the learning rate matched to the horizon, the mean absolute error of the blend exceeds that of the best model
by at most `B * √(log K / (2 T))`, which vanishes as `T` grows. -/
theorem blend_mean_regret (hK : 1 < K) {B : ℝ} (hB : 0 < B) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) {T : ℕ} (hT : 0 < T)
    (hs : ∀ t < T, spread x t ≤ B) (k : Fin K) :
    (∑ t ∈ Finset.range T, |blend (Real.sqrt (8 * Real.log K / (T * B ^ 2))) x y t - y t|) / T ≤
      (∑ t ∈ Finset.range T, |x t k - y t|) / T + B * Real.sqrt (Real.log K / (2 * T)) := by
  have hL : 0 < Real.log K := Real.log_pos (by exact_mod_cast hK)
  have hN : (0 : ℝ) < T := by exact_mod_cast hT
  set η := Real.sqrt (8 * Real.log K / (T * B ^ 2))
  have hη : 0 < η := Real.sqrt_pos.2 (by positivity)
  have hη2 : η ^ 2 = 8 * Real.log K / (T * B ^ 2) := Real.sq_sqrt (by positivity)
  -- this learning rate makes the two terms of the regret equal, and each is half of the bound
  have hlog : Real.log K / η = η / 8 * (T * B ^ 2) := by
    rw [div_eq_iff hη.ne', mul_right_comm, div_mul_eq_mul_div, ← sq, hη2]
    field_simp
  have hroot : Real.sqrt (Real.log K / (2 * T)) = B * η / 4 := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ B * η / 4), div_pow, mul_pow, hη2]
    congr 1
    field_simp
    norm_num
  have hspread : ∑ t ∈ Finset.range T, spread x t ^ 2 ≤ T * B ^ 2 := by
    have h0 t : 0 ≤ spread x t := (abs_nonneg _).trans (abs_sub_le_spread x t k k)
    simpa using Finset.sum_le_sum fun t ht => pow_le_pow_left₀ (h0 t) (hs t (Finset.mem_range.1 ht)) 2
  rw [hroot, div_le_iff₀ hN, add_mul, div_mul_cancel₀ _ hN.ne']
  linear_combination blend_regret hη x y T k + hlog + η / 8 * hspread

/-- A plain average is never worse than the average error of its members. -/
theorem average_le (v : Fin K → ℝ) (y : ℝ) : |(∑ k, v k) / K - y| ≤ (∑ k, |v k - y|) / K := by
  have h := abs_average_sub_le (p := fun _ => (K : ℝ)⁻¹) (fun _ => by positivity) (by simp) v y
  simpa only [inv_mul_eq_div, ← Finset.sum_div] using h

end Aggregation

#print axioms Aggregation.blend_causal
#print axioms Aggregation.abs_sub_le_spread
#print axioms Aggregation.abs_average_sub_le
#print axioms Aggregation.average_exp_le
#print axioms Aggregation.sum_weight_succ_le
#print axioms Aggregation.sum_weight_le
#print axioms Aggregation.blend_regret
#print axioms Aggregation.blend_mean_regret
#print axioms Aggregation.average_le

namespace Frozen

variable {K : ℕ} [NeZero K]

/-- Total absolute error of model `k` before round `t`. -/
def total (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) (k : Fin K) : ℝ := ∑ s ∈ Finset.range t, |x s k - y s|

noncomputable def weight (η : ℝ) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) (k : Fin K) : ℝ :=
  Real.exp (-η * total x y t k)

/-- The forecast issued at round `t`; it uses only outcomes before `t`. -/
noncomputable def blend (η : ℝ) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (t : ℕ) : ℝ :=
  (∑ k, weight η x y t k * x t k) / ∑ k, weight η x y t k

/-- Disagreement between the models at round `t`. -/
noncomputable def spread (x : ℕ → Fin K → ℝ) (t : ℕ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (x t) - Finset.univ.inf' Finset.univ_nonempty (x t)

/-- The blend looks only at the past. -/
theorem blend_causal (η : ℝ) (x : ℕ → Fin K → ℝ) {y y' : ℕ → ℝ} {t : ℕ} (h : ∀ s < t, y s = y' s) :
    blend η x y t = blend η x y' t := by
  exact Aggregation.blend_causal η x h

/-- **Guarantee against every model, in any weather.** -/
theorem blend_regret {η : ℝ} (hη : 0 < η) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) (T : ℕ) (k : Fin K) :
    ∑ t ∈ Finset.range T, |blend η x y t - y t| ≤
      ∑ t ∈ Finset.range T, |x t k - y t| + Real.log K / η + η / 8 * ∑ t ∈ Finset.range T, spread x t ^ 2 := by
  exact Aggregation.blend_regret hη x y T k

/-- With the learning rate matched to the horizon, the mean absolute error of the blend exceeds that of the best model
by at most `B * √(log K / (2 T))`, which vanishes as `T` grows. -/
theorem blend_mean_regret (hK : 1 < K) {B : ℝ} (hB : 0 < B) (x : ℕ → Fin K → ℝ) (y : ℕ → ℝ) {T : ℕ} (hT : 0 < T)
    (hs : ∀ t < T, spread x t ≤ B) (k : Fin K) :
    (∑ t ∈ Finset.range T, |blend (Real.sqrt (8 * Real.log K / (T * B ^ 2))) x y t - y t|) / T ≤
      (∑ t ∈ Finset.range T, |x t k - y t|) / T + B * Real.sqrt (Real.log K / (2 * T)) := by
  exact Aggregation.blend_mean_regret hK hB x y hT hs k

/-- A plain average is never worse than the average error of its members. -/
theorem average_le (v : Fin K → ℝ) (y : ℝ) : |(∑ k, v k) / K - y| ≤ (∑ k, |v k - y|) / K := by
  exact Aggregation.average_le v y

end Frozen

#print axioms Frozen.blend_causal
#print axioms Frozen.blend_regret
#print axioms Frozen.blend_mean_regret
#print axioms Frozen.average_le
