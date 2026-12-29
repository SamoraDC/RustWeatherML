import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import Mathlib.Probability.UniformOn
import Formal.Apprentice

/-!
# In an idealised world, no linear rule does better

If a station behaved exactly as the model supposes, how good would the apprentice be? The supposed world (`World`):
* the station differs from the common behaviour by coefficients `d`, drawn once from the prior and fixed for ever;
* every hour adds its own noise, independent of the other hours and of the station (only "uncorrelated" is used);
* the variance of that noise is known, and the hour is learned with weight `1 / variance`;
* nothing is forgotten.

In that world the apprentice has the smallest expected squared error among all linear rules on the same residuals, and
the variance it states, `σ² + share`, is the true one. "Expected" is an average over stations and noise.

The real station is not that world, so this is an idealisation and not a statement about the atmosphere:
* the errors are correlated in time, 0.36 at 3 hours and 0.16 at 6 hours, and with weights `1 / variance` that makes
  `share` too small (`Limits.correlated_hours`);
* stations change, and the program forgets;
* the program uses weights `κ / σ²` with `κ` about 0.24, learned from data. Smaller weights can make up for correlated
  hours. `forgetting_is_optimal_if` and `forgetting_is_optimal_only_if` say in which world they would be the best ones;
* the directions are fixed numbers here. In the program they come from inputs that include the station's past errors.

The network is trained on CRPS and scored on absolute error, and a result about squared error does not carry over.
That the model forecasts better than another one is measured with data, not proved.
-/

open MeasureTheory Matrix

namespace MasterApprentice

/-- The assumed world for `n` past hours of one station. Every field is an assumption, and `e_cov` (hours that are not
correlated) is known to be false for real errors. -/
structure World (p n : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) where
  /-- directions of the past hours -/
  dir : Fin n → Fin p → ℝ
  /-- noise variance of each past hour -/
  noise : Fin n → ℝ
  noise_pos : ∀ i, 0 < noise i
  /-- how the station differs from the common behaviour -/
  d : Fin p → Ω → ℝ
  /-- noise of the past hours -/
  e : Fin n → Ω → ℝ
  d_mem : ∀ k, MemLp (d k) 2 μ
  e_mem : ∀ i, MemLp (e i) 2 μ
  d_cov : ∀ j k, ∫ ω, d j ω * d k ω ∂μ = if j = k then 1 else 0
  e_cov : ∀ i j, ∫ ω, e i ω * e j ω ∂μ = if i = j then noise i else 0
  de_cov : ∀ k i, ∫ ω, d k ω * e i ω ∂μ = 0

namespace World

variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

/-- Residual seen at past hour `i`. -/
def resid (i : Fin n) (ω : Ω) : ℝ := (∑ k, W.dir i k * W.d k ω) + W.e i ω

/-- What a perfect knowledge of the station would add to the baseline for weather `φ`. -/
def truth (φ : Fin p → ℝ) (ω : Ω) : ℝ := ∑ k, φ k * W.d k ω

/-- Expected squared error of the linear rule that weights the past residuals by `a`. -/
noncomputable def mse (a : Fin n → ℝ) (φ : Fin p → ℝ) : ℝ :=
  ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ

/-- The hours as the apprentice stores them: weight = 1 / noise variance. -/
noncomputable def hours (ω : Ω) : List (Obs p) :=
  List.ofFn fun i => ⟨W.dir i, (W.noise i)⁻¹, W.resid i ω⟩

/-- Memory of the apprentice after those hours. -/
noncomputable def memory (ω : Ω) : Memory p := (W.hours ω).foldl Memory.learn Memory.empty

/-- The weights that the apprentice implicitly gives to the past residuals. -/
noncomputable def best (φ : Fin p → ℝ) (i : Fin n) : ℝ :=
  (W.noise i)⁻¹ * (W.dir i ⬝ᵥ (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ)

/-- The same when hour `i` is learned with any other weight `v i`: `best` is the case `v i = 1 / noise i`. -/
noncomputable def rule (v : Fin n → ℝ) (φ : Fin p → ℝ) (i : Fin n) : ℝ :=
  v i * (W.dir i ⬝ᵥ (1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ)

/-- Auxiliary: the residual of an hour has a finite second moment. -/
theorem memLp_resid (i : Fin n) : MemLp (W.resid i) 2 μ :=
  (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (W.dir i k)).add (W.e_mem i)

/-- Auxiliary: so has the error of a linear rule. -/
theorem memLp_error (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    MemLp (fun ω => (∑ i, a i * W.resid i ω) - W.truth φ ω) 2 μ :=
  (memLp_finsetSum _ fun i _ => (W.memLp_resid i).const_mul (a i)).sub
    (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (φ k))

/-- `mse` is always a genuine integral, never the 0 that Lean gives to a function that has none. -/
theorem mse_integrable (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    Integrable (fun ω => ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2) μ :=
  (W.memLp_error a φ).integrable_sq

/-- Expected square of a combination of variables that may be correlated. -/
theorem integral_sq_sum_cov {ι : Type*} [Fintype ι] {X : ι → Ω → ℝ} (hX : ∀ i, MemLp (X i) 2 μ) (c : ι → ℝ) :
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

/-- Expected square of a combination of uncorrelated variables. -/
theorem integral_sq_sum {ι : Type*} [Fintype ι] [DecidableEq ι] {X : ι → Ω → ℝ} {v : ι → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (hcov : ∀ i j, ∫ ω, X i ω * X j ω ∂μ = if i = j then v i else 0) (c : ι → ℝ) :
    ∫ ω, (∑ i, c i * X i ω) ^ 2 ∂μ = ∑ i, v i * c i ^ 2 := by
  rw [integral_sq_sum_cov hX c]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [hcov, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

/-- Exact expected squared error of any linear rule: what it leaves unexplained of `φ`, plus the noise it lets in.
Does not say: that this is the error against an observation, which has its own noise (`new_hour_error`). -/
theorem mse_eq (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = (∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2) + ∑ i, W.noise i * a i ^ 2 := by
  -- the error is a combination of the uncorrelated variables `d k` and `e i`
  have h := integral_sq_sum (X := Sum.elim W.d W.e) (v := Sum.elim (fun _ => 1) W.noise)
    (Sum.forall.2 ⟨W.d_mem, W.e_mem⟩)
    (by
      rintro (j | i) (k | l)
      · simpa using W.d_cov j k
      · simpa using W.de_cov j l
      · simpa [mul_comm] using W.de_cov k i
      · simpa using W.e_cov i l)
    (Sum.elim (fun k => (∑ i, a i * W.dir i k) - φ k) a)
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, one_mul] at h
  rw [← h, mse]
  congr 1 with ω
  congr 1
  simp only [resid, truth, mul_add, Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum,
    Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  ring

/-- Auxiliary: what a memory holds after hours with weights `v` and residuals `r`. -/
theorem learn_hours (v r : Fin n → ℝ) :
    (List.ofFn fun i => (⟨W.dir i, v i, r i⟩ : Obs p)).foldl Memory.learn Memory.empty =
      ⟨∑ j, v j • vecMulVec (W.dir j) (W.dir j), ∑ j, (v j * r j) • W.dir j⟩ := by
  simp only [foldl_learn, gram, rhs, Memory.empty, List.map_ofFn, List.sum_ofFn, Function.comp_apply, zero_add]

/-- What the apprentice stores after the past hours: their weighted normal equations. -/
theorem memory_eq (ω : Ω) :
    W.memory ω = ⟨∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j),
      ∑ j, ((W.noise j)⁻¹ * W.resid j ω) • W.dir j⟩ :=
  W.learn_hours _ _

/-- Auxiliary: the system of a memory with weights `v ≥ 0` is positive definite, hence invertible. -/
theorem rule_posDef {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) :
    (1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  one_add_posDef <| posSemidef_sum _ fun j _ => (posSemidef_vecMulVec_self_star (W.dir j)).smul (hv j)

/-- Auxiliary: the weights `1 / noise` are not negative. -/
theorem inv_noise_nonneg (i : Fin n) : 0 ≤ (W.noise i)⁻¹ := inv_nonneg.2 (W.noise_pos i).le

/-- The system solved by the apprentice is positive definite, hence invertible. -/
theorem precision_posDef : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  W.rule_posDef W.inv_noise_nonneg

/-- A forecast with any gain matrix `G` is a linear rule on what it accumulates. -/
theorem gain_eq_sum {q : ℕ} (G : Matrix (Fin q) (Fin q) ℝ) (ψ₀ : Fin q → ℝ) (ψ : Fin n → Fin q → ℝ)
    (c : Fin n → ℝ) : ψ₀ ⬝ᵥ G *ᵥ (∑ i, c i • ψ i) = ∑ i, c i * (ψ₀ ⬝ᵥ G *ᵥ ψ i) := by
  simp only [mulVec_sum, mulVec_smul, dotProduct_sum, dotProduct_smul, smul_eq_mul]

/-- The correction of a memory with weights `v` is the linear rule `rule v`. -/
theorem correction_eq_rule {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) (r : Fin n → ℝ) (φ : Fin p → ℝ) :
    φ ⬝ᵥ ((List.ofFn fun i => (⟨W.dir i, v i, r i⟩ : Obs p)).foldl Memory.learn Memory.empty).coef =
      ∑ i, W.rule v φ i * r i := by
  rw [learn_hours, Memory.coef, gain_eq_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [rule, dotProduct_mulVec_symm (W.rule_posDef hv).isHermitian.inv]
  ring

/-- The correction of the apprentice is the linear rule `best`.
Does not say: that this is the running program, which fades its memory and uses other weights. -/
theorem apprentice_eq_best (φ : Fin p → ℝ) (ω : Ω) :
    φ ⬝ᵥ (W.memory ω).coef = ∑ i, W.best φ i * W.resid i ω :=
  W.correction_eq_rule W.inv_noise_nonneg _ φ

/-- Auxiliary: what the weights `rule v` explain of `φ` is all of it but `(1 + S)⁻¹ φ`. -/
theorem rule_explains {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) (φ : Fin p → ℝ) :
    ∑ i, W.rule v φ i • W.dir i = φ - (1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ := by
  have h := mulVec_inv_mulVec (W.rule_posDef hv) φ
  rw [add_mulVec, one_mulVec, sum_mulVec] at h
  refine eq_sub_of_add_eq' (Eq.trans ?_ h)
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, smul_smul, rule]

/-- What the weights `best` leave unexplained of `φ` is `(1 + S)⁻¹ φ`. -/
theorem best_gap (φ : Fin p → ℝ) (k : Fin p) :
    (∑ i, W.best φ i * W.dir i k) - φ k =
      -((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k := by
  have h := congrFun (W.rule_explains W.inv_noise_nonneg φ) k
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.sub_apply] at h
  linarith [show ∑ i, W.best φ i * W.dir i k = _ from h]

/-- Normal equations: at `best` the expected squared error has zero slope in every direction `c`. -/
theorem best_stationary (c : Fin n → ℝ) (φ : Fin p → ℝ) :
    (∑ k, (∑ i, c i * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k)) +
      ∑ i, W.noise i * c i * W.best φ i = 0 := by
  have h : ∀ i, W.noise i * c i * W.best φ i =
      ∑ k, c i * W.dir i k * ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k := fun i => by
    have := (W.noise_pos i).ne'
    simp only [mul_assoc, ← Finset.mul_sum]
    rw [best, dotProduct]
    field_simp
  simp only [best_gap, h, Finset.sum_mul, mul_neg, Finset.sum_neg_distrib]
  rw [Finset.sum_comm, neg_add_cancel]

/-- Completing the square: what any other rule loses against `best`. -/
theorem mse_eq_best_add (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = W.mse (W.best φ) φ +
      ((∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) ^ 2) + ∑ i, W.noise i * (a i - W.best φ i) ^ 2) := by
  have h₁ : ∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2 = (∑ k, ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2) +
      (∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) ^ 2) +
      2 * ∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_mul, Finset.sum_sub_distrib]
    ring
  have h₂ : ∑ i, W.noise i * a i ^ 2 = (∑ i, W.noise i * W.best φ i ^ 2) +
      (∑ i, W.noise i * (a i - W.best φ i) ^ 2) + 2 * ∑ i, W.noise i * (a i - W.best φ i) * W.best φ i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [mse_eq, mse_eq, h₁, h₂]
  linear_combination 2 * W.best_stationary (fun i => a i - W.best φ i) φ

/-- **No linear rule does better in this world**: no fixed weights on the same past residuals have a smaller expected
squared error.
Does not say: that a rule which is not linear cannot win (`Limits.nonlinear_can_win`), or a rule that also adds a
constant (`best_is_optimal_offset`), or that the result holds at a given station or hour. -/
theorem best_is_optimal (a : Fin n → ℝ) (φ : Fin p → ℝ) : W.mse (W.best φ) φ ≤ W.mse a φ := by
  rw [W.mse_eq_best_add a φ]
  exact le_add_of_nonneg_right <| add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) <|
    Finset.sum_nonneg fun i _ => mul_nonneg (W.noise_pos i).le (sq_nonneg _)

/-- ... and any linear rule with other weights is strictly worse. That includes a memory that forgets, whenever its
weights are not `best`.
Does not say: how much worse. -/
theorem best_is_unique {a : Fin n → ℝ} {φ : Fin p → ℝ} (h : a ≠ W.best φ) : W.mse (W.best φ) φ < W.mse a φ := by
  obtain ⟨i, hi⟩ := Function.ne_iff.1 h
  rw [W.mse_eq_best_add a φ]
  exact lt_add_of_pos_right _ <| add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun _ _ => sq_nonneg _) <|
    Finset.sum_pos' (fun j _ => mul_nonneg (W.noise_pos j).le (sq_nonneg _))
      ⟨i, Finset.mem_univ i, mul_pos (W.noise_pos i) (sq_pos_of_ne_zero (sub_ne_zero.2 hi))⟩

/-- The rule may also add a constant, if the station coefficients and the noise have mean zero. This covers linear
filters whose prior mean is not zero. Without that condition a constant can win (`Limits.offset_can_win`). -/
theorem best_is_optimal_offset [IsProbabilityMeasure μ] (hd : ∀ k, ∫ ω, W.d k ω ∂μ = 0) (he : ∀ i, ∫ ω, W.e i ω ∂μ = 0)
    (a₀ : ℝ) (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse (W.best φ) φ ≤ ∫ ω, (a₀ + (∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ := by
  have hdi : ∀ k, Integrable (W.d k) μ := fun k => (W.d_mem k).integrable one_le_two
  have hri : ∀ i, Integrable (W.resid i) μ := fun i => (W.memLp_resid i).integrable one_le_two
  have hr : ∀ i, ∫ ω, W.resid i ω ∂μ = 0 := fun i => by
    simp only [resid]
    rw [integral_add (integrable_finsetSum _ fun k _ => (hdi k).const_mul _) ((W.e_mem i).integrable one_le_two),
      integral_finsetSum _ fun k _ => (hdi k).const_mul _]
    simp [integral_const_mul, hd, he]
  -- the error without the constant has mean zero, so the constant only adds its own square
  have hZ : ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ∂μ = 0 := by
    simp only [truth]
    rw [integral_sub (integrable_finsetSum _ fun i _ => (hri i).const_mul _)
      (integrable_finsetSum _ fun k _ => (hdi k).const_mul _), integral_finsetSum _ fun i _ => (hri i).const_mul _,
      integral_finsetSum _ fun k _ => (hdi k).const_mul _]
    simp [integral_const_mul, hd, hr]
  have hsq : ∀ ω, (a₀ + (∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 = a₀ ^ 2 +
      2 * a₀ * ((∑ i, a i * W.resid i ω) - W.truth φ ω) + ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 :=
    fun ω => by ring
  have hi := ((W.memLp_error a φ).integrable one_le_two).const_mul (2 * a₀)
  have hi' : Integrable (fun ω => a₀ ^ 2 + 2 * a₀ * ((∑ i, a i * W.resid i ω) - W.truth φ ω)) μ :=
    (integrable_const _).add hi
  simp_rw [hsq]
  rw [integral_add hi' (W.mse_integrable a φ), integral_add (integrable_const _) hi, integral_const_mul, hZ]
  simp only [integral_const, probReal_univ, one_smul, mul_zero, add_zero]
  exact (W.best_is_optimal a φ).trans (le_add_of_nonneg_left (sq_nonneg a₀))

/-- **In this world `share` is true**: it is the expected squared error of the correction.
Does not say: anything about the error against an observation (`new_hour_error`), or about real data, whose hours are
correlated. -/
theorem stated_uncertainty_is_true (φ : Fin p → ℝ) (ω : Ω) : W.mse (W.best φ) φ = (W.memory ω).share φ := by
  have hk : ∀ k, φ k * ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k =
      ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2 -
        (∑ i, W.best φ i * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k) := fun k => by
    linear_combination φ k * W.best_gap φ k
  have hn : ∑ i, W.noise i * W.best φ i ^ 2 = ∑ i, W.noise i * W.best φ i * W.best φ i :=
    Finset.sum_congr rfl fun i _ => by ring
  rw [mse_eq, memory_eq, Memory.share, dotProduct, Finset.sum_congr rfl fun k _ => hk k, Finset.sum_sub_distrib, hn]
  linear_combination W.best_stationary (W.best φ) φ

/-- **In this world the stated variance is true.** Against a new observation, whose noise `e₀` has variance `σ²` and is
not correlated with the station or with the past noise, the expected squared error of the forecast is `σ² + share`. That
is `Memory.variance`, what the program states; its first version stated `σ² (1 + share)` (`Limits.first_variance_iff`).
Does not say: that the stated spread is right for real forecasts. That is checked with data. -/
theorem new_hour_error (f : ℝ) (φ : Fin p → ℝ) (ω₀ : Ω) {σ : ℝ} {e₀ : Ω → ℝ} (h₀ : MemLp e₀ 2 μ)
    (hσ : ∫ ω, e₀ ω * e₀ ω ∂μ = σ ^ 2) (hd : ∀ k, ∫ ω, W.d k ω * e₀ ω ∂μ = 0) (he : ∀ i, ∫ ω, W.e i ω * e₀ ω ∂μ = 0) :
    ∫ ω, ((W.memory ω).forecast f φ - (f + W.truth φ ω + e₀ ω)) ^ 2 ∂μ = (W.memory ω₀).variance σ φ := by
  -- the error is a combination of the uncorrelated variables `d k`, `e i` and `e₀`
  have h := integral_sq_sum (μ := μ) (X := Sum.elim (Sum.elim W.d W.e) fun _ : Unit => e₀)
    (v := Sum.elim (Sum.elim (fun _ => 1) W.noise) fun _ => σ ^ 2)
    (by rintro ((k | i) | _) <;> simp [W.d_mem, W.e_mem, h₀])
    (by
      rintro ((j | i) | _) ((k | l) | _)
      · simpa using W.d_cov j k
      · simpa using W.de_cov j l
      · simpa using hd j
      · simpa [mul_comm] using W.de_cov k i
      · simpa using W.e_cov i l
      · simpa using he i
      · simpa [mul_comm] using hd k
      · simpa [mul_comm] using he l
      · simpa using hσ)
    (Sum.elim (Sum.elim (fun k => (∑ i, W.best φ i * W.dir i k) - φ k) (W.best φ)) fun _ => -1)
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, one_mul, Finset.univ_unique, Finset.sum_singleton] at h
  have hE : ∀ ω, (W.memory ω).forecast f φ - (f + W.truth φ ω + e₀ ω) =
      ∑ k, ((∑ i, W.best φ i * W.dir i k) - φ k) * W.d k ω + ∑ i, W.best φ i * W.e i ω + -1 * e₀ ω := fun ω => by
    rw [Memory.forecast, W.apprentice_eq_best]
    simp only [resid, truth, mul_add, Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum,
      Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
    ring
  simp_rw [hE, h]
  rw [Memory.variance, ← W.stated_uncertainty_is_true φ ω₀, W.mse_eq]
  ring

/-- **On average, correcting is not worse than not correcting**, in this world and for the same baseline.
Does not say: that it is never worse at a given station or hour (`Limits.worse_in_some_case`), or that the model beats a
global network trained on its own, which is another baseline. That gain is measured, not proved. -/
theorem le_no_correction (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤ ∫ ω, (0 - W.truth φ ω) ^ 2 ∂μ := by
  simpa only [mse, apprentice_eq_best, Pi.zero_apply, zero_mul, Finset.sum_const_zero] using W.best_is_optimal 0 φ

/-- On average not worse than any fixed linear filter with prior mean zero on the same residuals, whatever its `q`
regressors `ψ`, their present values `ψ₀`, its weights `v` and its prior precision `C` (the inverse of the prior
covariance).
Does not say: that the filter used before by the project is worse. That one corrects another baseline, has a prior mean
that is not zero, cuts large surprises and adapts its noise to the data; the last two are not linear. That comparison is
measured, not proved. -/
theorem le_linear_filter {q : ℕ} (ψ : Fin n → Fin q → ℝ) (ψ₀ : Fin q → ℝ) (v : Fin n → ℝ)
    (C : Matrix (Fin q) (Fin q) ℝ) (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤
    ∫ ω, (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ (∑ i, (v i * W.resid i ω) • ψ i) - W.truth φ ω) ^ 2 ∂μ := by
  have h := W.best_is_optimal (fun i => v i * (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ ψ i)) φ
  simpa only [mse, apprentice_eq_best, gain_eq_sum, mul_right_comm] using h

/-! ## The memory that forgets -/

/-- If `weight * γ ^ age` is one over the noise variance of every hour, the memory that forgets is `W.memory`, and every
theorem above about `W.memory` holds for it, `new_hour_error` included. -/
theorem run_eq_memory {γ : ℝ} {days : List (List (Obs p))} {ω : Ω} (h : aged γ days = W.hours ω) :
    Memory.run γ days = W.memory ω := by
  rw [run_eq_aged, h, memory]

/-- So the memory that forgets is optimal **if** the world is noisier for older hours. With the weights `κ / σ²` of the
program, that is a world where the noise of a past hour has variance `σ² / (κ γ ^ age)`: about four times what the
network states when the hour is recent, and more as it gets older. (Hourly rows get a third of the weight, so twelve
times.)
Does not say: that forgetting is the best answer to a station that changes. In `World` the station never does. -/
theorem forgetting_is_optimal_if {γ : ℝ} {days : Ω → List (List (Obs p))} (h : ∀ ω, aged γ (days ω) = W.hours ω)
    (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (Memory.run γ (days ω)).coef - W.truth φ ω) ^ 2 ∂μ ≤ W.mse a φ := by
  simpa only [W.run_eq_memory (h _), mse, apprentice_eq_best] using W.best_is_optimal a φ

/-- Auxiliary: a rule with weights `v` is optimal for every `φ` only if `v` is one over the noise variance at every hour
whose direction is not zero. -/
theorem rule_optimal_only_if {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) (h : ∀ φ, W.mse (W.rule v φ) φ ≤ W.mse (W.best φ) φ)
    {i : Fin n} (hi : W.dir i ≠ 0) : v i = (W.noise i)⁻¹ := by
  -- `best` is the only optimal rule, so the two rules agree for every `φ`
  have heq : ∀ φ, W.rule v φ = W.rule (fun i => (W.noise i)⁻¹) φ := fun φ => by
    by_contra hne
    exact (W.best_is_unique hne).not_ge (h φ)
  -- then the two systems have the same solutions; take the `φ` whose solution is the direction of hour `i`
  set P := 1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j) with hP
  have hsol : P⁻¹ *ᵥ (P *ᵥ W.dir i) = W.dir i := by
    rw [mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det P).1 (W.rule_posDef hv).isUnit), one_mulVec]
  have hgap := (W.rule_explains hv (P *ᵥ W.dir i)).symm.trans (by rw [heq]) |>.trans
    (W.rule_explains W.inv_noise_nonneg (P *ᵥ W.dir i))
  have hrule := congrFun (heq (P *ᵥ W.dir i)) i
  rw [sub_right_inj, ← hP, hsol] at hgap
  rw [rule, rule, ← hP, hsol, ← hgap] at hrule
  exact mul_right_cancel₀ (dotProduct_self_eq_zero.not.2 hi) hrule

/-- ... and **only if**. Let the archive hold the hours of the world with other weights, `v i` being `weight * γ ^ age`.
If the memory that forgets is as good as `best` for every `φ`, then `v i` is one over the noise variance at every hour
whose direction is not zero. So two such hours with the same noise and the same weight, learned on different days, are
enough to make a memory that fades (`0 < γ < 1`) worse than `best` for some `φ`. -/
theorem forgetting_is_optimal_only_if {γ : ℝ} {days : Ω → List (List (Obs p))} {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i)
    (hdays : ∀ ω, aged γ (days ω) = List.ofFn fun i => ⟨W.dir i, v i, W.resid i ω⟩)
    (h : ∀ φ, ∫ ω, (φ ⬝ᵥ (Memory.run γ (days ω)).coef - W.truth φ ω) ^ 2 ∂μ ≤ W.mse (W.best φ) φ)
    {i : Fin n} (hi : W.dir i ≠ 0) : v i = (W.noise i)⁻¹ :=
  W.rule_optimal_only_if hv (fun φ => by simpa only [run_eq_aged, hdays, W.correction_eq_rule hv, mse] using h φ) hi

/-! ## Old names, kept so that older text still works -/

/-- Old name of `le_no_correction`, with an argument `ω` that was never used. -/
@[deprecated le_no_correction +typeChanged (since := "2026-12-25")]
theorem le_global_model (φ : Fin p → ℝ) (_ω : Ω) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤ ∫ ω, (0 - W.truth φ ω) ^ 2 ∂μ :=
  W.le_no_correction φ

/-- Old name of `le_linear_filter`. The name promised too much: the old filter of the project is not covered. -/
@[deprecated le_linear_filter (since := "2026-12-25")]
alias le_old_filter := le_linear_filter

end World

open ProbabilityTheory in
/-- **The assumptions do not contradict each other.** For any directions and any positive noise variances, toss one fair
coin per coefficient and one per hour: the signs, scaled by the standard deviations, form a world with exactly those
directions and variances on a finite probability space (`p = n = 1` is two independent signs).
Does not say: that the atmosphere is such a world. -/
theorem world_exists {p n : ℕ} (dir : Fin n → Fin p → ℝ) (noise : Fin n → ℝ) (h : ∀ i, 0 < noise i) :
    ∃ W : World p n (uniformOn (Set.univ : Set (Fin p ⊕ Fin n → Bool))), W.dir = dir ∧ W.noise = noise := by
  let s : Fin p ⊕ Fin n → ℝ := Sum.elim (fun _ => 1) fun i => √(noise i)
  let X : Fin p ⊕ Fin n → (Fin p ⊕ Fin n → Bool) → ℝ := fun i ω => s i * if ω i then 1 else -1
  have hX : ∀ i j, ∫ ω, X i ω * X j ω ∂(uniformOn Set.univ) = if i = j then s i * s i else 0 := by
    intro i j
    split_ifs with hij
    · have hsq : ∀ ω, X i ω * X j ω = s i * s i := fun ω => by
        subst hij
        simp only [X]
        split_ifs <;> ring
      simp [hsq]
    · -- tossing coin `i` the other way changes the sign of the product and keeps the probability
      rw [integral_fintype .of_finite]
      refine Finset.sum_involution (fun ω _ => Function.update ω i (!ω i)) (fun ω _ => ?_) (fun ω _ _ hω => ?_)
        (by simp) (by simp)
      · simp only [X, measureReal_def, uniformOn_univ, Function.update_of_ne (Ne.symm hij), Function.update_self]
        cases ω i <;> cases ω j <;> simp
      · simpa using congrFun hω i
  exact ⟨⟨dir, noise, h, fun k => X (.inl k), fun i => X (.inr i), fun _ => .of_discrete, fun _ => .of_discrete,
    fun j k => by simpa [s] using hX (.inl j) (.inl k),
    fun i j => by simpa [s, Real.mul_self_sqrt (h i).le] using hX (.inr i) (.inr j),
    fun k i => by simpa using hX (.inl k) (.inr i)⟩, rfl, rfl⟩

end MasterApprentice
