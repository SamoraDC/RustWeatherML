import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import Mathlib.Probability.UniformOn
import Formal.Apprentice

/-!
# If the hypothesis is true, nothing linear does better

The generating hypothesis: stations answer the same weather through shared directions; station `s` differs by a
coefficient vector `d` drawn before any data, and every observed hour adds noise with its own variance. Only second
moments are assumed (no Gaussian law). Under this hypothesis the forecast of the apprentice has the smallest expected
squared error among ALL linear uses of the same past, including the old filter with any regressors and weights and the
global model that ignores the station's past, and the uncertainty it states equals its true expected squared error.
Nothing here says that the hypothesis holds for the real atmosphere: that is measured with data, not proved.
-/

open MeasureTheory Matrix

namespace MasterApprentice

/-- The generating hypothesis for `n` past hours of one station. -/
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

/-- Expected square of a combination of uncorrelated variables. -/
theorem integral_sq_sum {ι : Type*} [Fintype ι] [DecidableEq ι] {X : ι → Ω → ℝ} {v : ι → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (hcov : ∀ i j, ∫ ω, X i ω * X j ω ∂μ = if i = j then v i else 0) (c : ι → ℝ) :
    ∫ ω, (∑ i, c i * X i ω) ^ 2 ∂μ = ∑ i, v i * c i ^ 2 := by
  have hint : ∀ i j, Integrable (fun ω => c i * c j * (X i ω * X j ω)) μ := fun i j =>
    ((hX i).integrable_mul (hX j)).const_mul _
  have hsq : ∀ ω, (∑ i, c i * X i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (X i ω * X j ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hsq]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => hint i j]
  simp only [integral_const_mul, hcov, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

/-- Exact expected squared error of any linear rule. -/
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

/-- What the apprentice stores after the past hours: their weighted normal equations. -/
theorem memory_eq (ω : Ω) :
    W.memory ω = ⟨∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j),
      ∑ j, ((W.noise j)⁻¹ * W.resid j ω) • W.dir j⟩ := by
  have h : ∀ (l : List (Obs p)) (m : Memory p), l.foldl Memory.learn m =
      ⟨m.S + (l.map fun o => o.weight • vecMulVec o.dir o.dir).sum,
        m.b + (l.map fun o => (o.weight * o.resid) • o.dir).sum⟩ := by
    intro l
    induction l with
    | nil => intro m; simp only [List.foldl_nil, List.map_nil, List.sum_nil, add_zero]
    | cons o l ih => intro m; simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih, Memory.learn, add_assoc]
  simp only [memory, hours, h, Memory.empty, List.map_ofFn, List.sum_ofFn, Function.comp_apply, zero_add]

/-- The system solved by the apprentice is positive definite, hence invertible. -/
theorem precision_posDef : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  PosDef.one.add_posSemidef <| posSemidef_sum _ fun j _ =>
    (by simpa using posSemidef_vecMulVec_self_star (W.dir j) : (vecMulVec (W.dir j) (W.dir j)).PosSemidef).smul
      (inv_nonneg.2 (W.noise_pos j).le)

/-- A forecast with any gain matrix `G` is a linear rule on what it accumulates. -/
theorem gain_eq_sum {q : ℕ} (G : Matrix (Fin q) (Fin q) ℝ) (ψ₀ : Fin q → ℝ) (ψ : Fin n → Fin q → ℝ)
    (c : Fin n → ℝ) : ψ₀ ⬝ᵥ G *ᵥ (∑ i, c i • ψ i) = ∑ i, c i * (ψ₀ ⬝ᵥ G *ᵥ ψ i) := by
  simp only [mulVec_sum, mulVec_smul, dotProduct_sum, dotProduct_smul, smul_eq_mul]

/-- The correction of the apprentice is the linear rule `best`. -/
theorem apprentice_eq_best (φ : Fin p → ℝ) (ω : Ω) :
    φ ⬝ᵥ (W.memory ω).coef = ∑ i, W.best φ i * W.resid i ω := by
  have hsymm := W.precision_posDef.isHermitian.inv.eq
  rw [conjTranspose_eq_transpose_of_trivial] at hsymm
  rw [memory_eq, Memory.coef, gain_eq_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [best, dotProduct_mulVec, ← mulVec_transpose, hsymm, dotProduct_comm]
  ring

/-- What the weights `best` leave unexplained of `φ` is `(1 + S)⁻¹ φ`. -/
theorem best_gap (φ : Fin p → ℝ) (k : Fin p) :
    (∑ i, W.best φ i * W.dir i k) - φ k =
      -((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k := by
  have h : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)) *ᵥ
      ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) = φ := by
    rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 W.precision_posDef.isUnit), one_mulVec]
  have hk := congrFun h k
  rw [add_mulVec, one_mulVec, sum_mulVec] at hk
  simp only [Pi.add_apply, Finset.sum_apply, smul_mulVec, vecMulVec_mulVec, Pi.smul_apply, smul_eq_mul,
    MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op] at hk
  have hs : ∑ i, W.best φ i * W.dir i k = ∑ i, (W.noise i)⁻¹ * (W.dir i k *
      W.dir i ⬝ᵥ (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) :=
    Finset.sum_congr rfl fun i _ => by rw [best]; ring
  linarith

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

/-- **Best linear use of the past**: no other weights have a smaller expected squared error. -/
theorem best_is_optimal (a : Fin n → ℝ) (φ : Fin p → ℝ) : W.mse (W.best φ) φ ≤ W.mse a φ := by
  rw [W.mse_eq_best_add a φ]
  exact le_add_of_nonneg_right <| add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) <|
    Finset.sum_nonneg fun i _ => mul_nonneg (W.noise_pos i).le (sq_nonneg _)

/-- ... and any rule with other weights is strictly worse. -/
theorem best_is_unique {a : Fin n → ℝ} {φ : Fin p → ℝ} (h : a ≠ W.best φ) : W.mse (W.best φ) φ < W.mse a φ := by
  obtain ⟨i, hi⟩ := Function.ne_iff.1 h
  rw [W.mse_eq_best_add a φ]
  exact lt_add_of_pos_right _ <| add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun _ _ => sq_nonneg _) <|
    Finset.sum_pos' (fun j _ => mul_nonneg (W.noise_pos j).le (sq_nonneg _))
      ⟨i, Finset.mem_univ i, mul_pos (W.noise_pos i) (sq_pos_of_ne_zero (sub_ne_zero.2 hi))⟩

/-- **The stated uncertainty is the true one.** -/
theorem stated_uncertainty_is_true (φ : Fin p → ℝ) (ω : Ω) : W.mse (W.best φ) φ = (W.memory ω).share φ := by
  have hk : ∀ k, φ k * ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k =
      ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2 -
        (∑ i, W.best φ i * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k) := fun k => by
    linear_combination φ k * W.best_gap φ k
  have hn : ∑ i, W.noise i * W.best φ i ^ 2 = ∑ i, W.noise i * W.best φ i * W.best φ i :=
    Finset.sum_congr rfl fun i _ => by ring
  rw [mse_eq, memory_eq, Memory.share, dotProduct, Finset.sum_congr rfl fun k _ => hk k, Finset.sum_sub_distrib, hn]
  linear_combination W.best_stationary (W.best φ) φ

/-- Never worse than the global model, which ignores the station's past. -/
theorem le_global_model (φ : Fin p → ℝ) (ω : Ω) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤ ∫ ω, (0 - W.truth φ ω) ^ 2 ∂μ := by
  simpa only [mse, apprentice_eq_best, Pi.zero_apply, zero_mul, Finset.sum_const_zero] using W.best_is_optimal 0 φ

/-- Never worse than the old hierarchical filter, whatever its `q` regressors `ψ`, their values `ψ₀` now, its weights
`v` and its prior covariance `C` were. -/
theorem le_old_filter {q : ℕ} (ψ : Fin n → Fin q → ℝ) (ψ₀ : Fin q → ℝ) (v : Fin n → ℝ)
    (C : Matrix (Fin q) (Fin q) ℝ) (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤
    ∫ ω, (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ (∑ i, (v i * W.resid i ω) • ψ i) - W.truth φ ω) ^ 2 ∂μ := by
  have h := W.best_is_optimal (fun i => v i * (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ ψ i)) φ
  simpa only [mse, apprentice_eq_best, gain_eq_sum, mul_right_comm] using h

end World

open ProbabilityTheory in
/-- **The hypothesis is not contradictory.** For any directions and any positive noise variances, toss one fair coin per
coefficient and one per hour: the signs, scaled by the standard deviations, form a world with exactly those directions
and variances on a finite probability space (`p = n = 1` is two independent signs). -/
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

namespace MasterApprentice

namespace World

/-- Without a mean-zero assumption, a rule with a constant offset can beat `best`. -/
theorem offset_can_win : ∃ W : World 1 0 (Measure.dirac ()),
    ∫ ω, (1 + (∑ i, (0 : Fin 0 → ℝ) i * W.resid i ω) - W.truth 1 ω) ^ 2 ∂(Measure.dirac ()) < W.mse (W.best 1) 1 := by
  refine ⟨⟨fun i => i.elim0, fun i => i.elim0, fun i => i.elim0, fun _ _ => 1, fun i => i.elim0, fun _ => memLp_const 1,
    fun i => i.elim0, fun j k => by simp [Subsingleton.elim j k], fun i => i.elim0, fun _ i => i.elim0⟩, ?_⟩
  simp [truth, mse]

/-- With mean-zero `d` and `e` on a probability space, no rule with an offset does better either. -/
theorem best_is_optimal_offset {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (W : World p n μ) (hd : ∀ k, ∫ ω, W.d k ω ∂μ = 0) (he : ∀ i, ∫ ω, W.e i ω ∂μ = 0)
    (a₀ : ℝ) (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse (W.best φ) φ ≤ ∫ ω, (a₀ + (∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ := by
  have hdi : ∀ k, Integrable (W.d k) μ := fun k => (W.d_mem k).integrable one_le_two
  have hei : ∀ i, Integrable (W.e i) μ := fun i => (W.e_mem i).integrable one_le_two
  have hr : ∀ i, MemLp (W.resid i) 2 μ := fun i =>
    (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (W.dir i k)).add (W.e_mem i)
  have hZ : MemLp (fun ω => (∑ i, a i * W.resid i ω) - W.truth φ ω) 2 μ :=
    (memLp_finsetSum _ fun i _ => (hr i).const_mul (a i)).sub (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (φ k))
  have hr0 : ∀ i, ∫ ω, W.resid i ω ∂μ = 0 := fun i => by
    simp only [resid]
    rw [integral_add (integrable_finsetSum _ fun k _ => (hdi k).const_mul _) (hei i),
      integral_finsetSum _ fun k _ => (hdi k).const_mul _]
    simp [integral_const_mul, hd, he]
  have hZ0 : ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ∂μ = 0 := by
    simp only [truth]
    rw [integral_sub (integrable_finsetSum _ fun i _ => ((hr i).integrable one_le_two).const_mul _)
      (integrable_finsetSum _ fun k _ => (hdi k).const_mul _),
      integral_finsetSum _ fun i _ => ((hr i).integrable one_le_two).const_mul _,
      integral_finsetSum _ fun k _ => (hdi k).const_mul _]
    simp [integral_const_mul, hd, hr0]
  have hsq : ∀ ω, (a₀ + (∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 = a₀ ^ 2 +
      2 * a₀ * ((∑ i, a i * W.resid i ω) - W.truth φ ω) + ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 :=
    fun ω => by ring
  simp_rw [hsq]
  have hi : Integrable (fun ω => a₀ ^ 2 + 2 * a₀ * ((∑ i, a i * W.resid i ω) - W.truth φ ω)) μ :=
    (integrable_const _).add ((hZ.integrable one_le_two).const_mul _)
  rw [integral_add hi hZ.integrable_sq, integral_add (integrable_const _) ((hZ.integrable one_le_two).const_mul _),
    integral_const_mul, hZ0]
  have := W.best_is_optimal a φ
  simp only [integral_const, probReal_univ, one_smul, mul_zero, add_zero]
  exact this.trans (le_add_of_nonneg_left (sq_nonneg a₀))

end World

/-- Forgetting is the same as giving every past hour `γ` times its weight, i.e. `1 / γ` times its noise variance. -/
theorem fade_foldl {p : ℕ} (γ : ℝ) (l : List (Obs p)) (m : Memory p) : (l.foldl Memory.learn m).fade γ =
    (l.map fun o => { o with weight := γ * o.weight }).foldl Memory.learn (m.fade γ) := by
  induction l generalizing m with
  | nil => rfl
  | cons o l ih =>
    simp only [List.foldl_cons, List.map_cons, ih]
    congr 1
    simp only [Memory.fade, Memory.learn, smul_add, smul_smul, mul_assoc]

end MasterApprentice

#print axioms MasterApprentice.World.offset_can_win
#print axioms MasterApprentice.World.best_is_optimal_offset
#print axioms MasterApprentice.fade_foldl
