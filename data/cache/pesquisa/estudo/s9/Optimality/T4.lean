import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import Mathlib.Probability.UniformOn
import Formal.Apprentice

open MeasureTheory Matrix

namespace MasterApprentice

structure World (p n : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) where
  dir : Fin n → Fin p → ℝ
  noise : Fin n → ℝ
  noise_pos : ∀ i, 0 < noise i
  d : Fin p → Ω → ℝ
  e : Fin n → Ω → ℝ
  d_mem : ∀ k, MemLp (d k) 2 μ
  e_mem : ∀ i, MemLp (e i) 2 μ
  d_cov : ∀ j k, ∫ ω, d j ω * d k ω ∂μ = if j = k then 1 else 0
  e_cov : ∀ i j, ∫ ω, e i ω * e j ω ∂μ = if i = j then noise i else 0
  de_cov : ∀ k i, ∫ ω, d k ω * e i ω ∂μ = 0

namespace World

variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

def resid (i : Fin n) (ω : Ω) : ℝ := (∑ k, W.dir i k * W.d k ω) + W.e i ω

def truth (φ : Fin p → ℝ) (ω : Ω) : ℝ := ∑ k, φ k * W.d k ω

noncomputable def mse (a : Fin n → ℝ) (φ : Fin p → ℝ) : ℝ :=
  ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ

noncomputable def hours (ω : Ω) : List (Obs p) :=
  List.ofFn fun i => ⟨W.dir i, (W.noise i)⁻¹, W.resid i ω⟩

noncomputable def memory (ω : Ω) : Memory p := (W.hours ω).foldl Memory.learn Memory.empty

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
  simp_rw [integral_const_mul, hcov]
  simp
  ring

/-- Exact expected squared error of any linear rule. -/
theorem mse_eq (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = (∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2) + ∑ i, W.noise i * a i ^ 2 := by
  have h := integral_sq_sum (X := Sum.elim W.d W.e) (v := Sum.elim 1 W.noise)
    (Sum.forall.2 ⟨W.d_mem, W.e_mem⟩)
    (by
      rintro (j | i) (k | l)
      · simpa using W.d_cov j k
      · simpa using W.de_cov j l
      · simpa [mul_comm] using W.de_cov k i
      · simpa using W.e_cov i l)
    (Sum.elim (fun k => (∑ i, a i * W.dir i k) - φ k) a)
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Pi.one_apply, one_mul] at h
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
    | nil => simp
    | cons o l ih => intro m; simp [ih, Memory.learn, add_assoc]
  simp [memory, hours, h, Memory.empty, List.map_ofFn, List.sum_ofFn]

/-- The system solved by the apprentice is positive definite, hence invertible. -/
theorem system_posDef : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  PosDef.one.add_posSemidef <| posSemidef_sum _ fun j _ =>
    (by simpa using posSemidef_vecMulVec_self_star (W.dir j) : (vecMulVec (W.dir j) (W.dir j)).PosSemidef).smul
      (inv_nonneg.2 (W.noise_pos j).le)

/-- Normal equations: what the weights `best` leave unexplained of `φ` is `(1 + S)⁻¹ φ`. -/
theorem best_gap (φ : Fin p → ℝ) (k : Fin p) :
    (∑ i, W.best φ i * W.dir i k) - φ k =
      -((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k := by
  have h : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)) *ᵥ
      ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) = φ := by
    rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 W.system_posDef.isUnit), one_mulVec]
  have hk := congrFun h k
  rw [add_mulVec, one_mulVec, sum_mulVec] at hk
  simp only [Pi.add_apply, Finset.sum_apply, smul_mulVec, vecMulVec_mulVec, Pi.smul_apply, smul_eq_mul,
    MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op] at hk
  have hs : ∑ i, W.best φ i * W.dir i k = ∑ i, (W.noise i)⁻¹ * (W.dir i k *
      W.dir i ⬝ᵥ (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) :=
    Finset.sum_congr rfl fun i _ => by rw [best]; ring
  linarith

/-- Pairing the unexplained part with any combination `c` of the past directions. -/
theorem sum_dir_mul_gap (c : Fin n → ℝ) (φ : Fin p → ℝ) :
    ∑ k, (∑ i, c i * W.dir i k) * ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k =
      ∑ i, c i * (W.noise i * W.best φ i) := by
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [best, mul_inv_cancel_left₀ (W.noise_pos i).ne', dotProduct, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- Completing the square: what any other rule loses against `best`. -/
theorem mse_eq_best_add (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = W.mse (W.best φ) φ +
      ((∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) ^ 2) + ∑ i, W.noise i * (a i - W.best φ i) ^ 2) := by
  have hx := W.sum_dir_mul_gap (fun i => a i - W.best φ i) φ
  have hk := W.best_gap φ
  set u := (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ
  have h₁ : ∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2 = (∑ k, ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2) +
      (∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) ^ 2) - 2 * ∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) * u k := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_mul, Finset.sum_sub_distrib]
    linear_combination 2 * ((∑ i, a i * W.dir i k) - ∑ i, W.best φ i * W.dir i k) * hk k
  have h₂ : ∑ i, W.noise i * a i ^ 2 = (∑ i, W.noise i * W.best φ i ^ 2) +
      (∑ i, W.noise i * (a i - W.best φ i) ^ 2) + 2 * ∑ i, (a i - W.best φ i) * (W.noise i * W.best φ i) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [mse_eq, mse_eq, h₁, h₂, hx]
  ring

/-- A forecast with any gain matrix `G` is a linear rule on what it accumulates. -/
theorem gain_eq_sum {q : ℕ} (G : Matrix (Fin q) (Fin q) ℝ) (ψ₀ : Fin q → ℝ) (ψ : Fin n → Fin q → ℝ)
    (c : Fin n → ℝ) : ψ₀ ⬝ᵥ G *ᵥ (∑ i, c i • ψ i) = ∑ i, c i * (ψ₀ ⬝ᵥ G *ᵥ ψ i) := by
  simp [mulVec_sum, mulVec_smul, dotProduct_sum]

/-- The correction of the apprentice is the linear rule `best`. -/
theorem apprentice_eq_best (φ : Fin p → ℝ) (ω : Ω) :
    φ ⬝ᵥ (W.memory ω).coef = ∑ i, W.best φ i * W.resid i ω := by
  have hsymm := (W.system_posDef.isHermitian.inv).eq
  rw [conjTranspose_eq_transpose_of_trivial] at hsymm
  rw [memory_eq, Memory.coef, gain_eq_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [best, dotProduct_mulVec, ← mulVec_transpose, hsymm, dotProduct_comm]
  ring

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
  have hx := W.sum_dir_mul_gap (W.best φ) φ
  have hk := W.best_gap φ
  rw [mse_eq, memory_eq, Memory.share]
  set u := (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ
  have h : φ ⬝ᵥ u = (∑ k, ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2) + ∑ k, (∑ i, W.best φ i * W.dir i k) * u k := by
    rw [dotProduct, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by linear_combination (-(∑ i, W.best φ i * W.dir i k) + φ k) * hk k
  rw [h, hx]
  exact congrArg _ (Finset.sum_congr rfl fun i _ => by ring)

/-- Never worse than the global model, which ignores the station's past. -/
theorem le_global_model (φ : Fin p → ℝ) (ω : Ω) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤ ∫ ω, (0 - W.truth φ ω) ^ 2 ∂μ := by
  simpa [mse, apprentice_eq_best] using W.best_is_optimal 0 φ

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
