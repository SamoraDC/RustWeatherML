import Formal.Apprentice

open Matrix
namespace MasterApprentice
open Memory
variable {p : ℕ}

noncomputable def Memory.variance (m : Memory p) (σ : ℝ) (φ : Fin p → ℝ) : ℝ := σ ^ 2 + m.share φ

/-! silent day -/
theorem run_silent_day (γ : ℝ) (days : List (List (Obs p))) : run γ (days ++ [[]]) = (run γ days).fade γ := by
  simp [run, day]

/-! aged -/
def aged (γ : ℝ) (days : List (List (Obs p))) : List (Obs p) :=
  (days.mapIdx fun i hours => hours.map fun o => { o with weight := γ ^ (days.length - 1 - i) * o.weight }).flatten

/-- Auxiliary: multiplying every weight of a list of hours by `c` multiplies its normal equations by `c`. -/
lemma gram_rhs_scale (c : ℝ) (hours : List (Obs p)) :
    gram (hours.map fun o => { o with weight := c * o.weight }) = c • gram hours ∧
      rhs (hours.map fun o => { o with weight := c * o.weight }) = c • rhs hours := by
  constructor <;> simp [gram, rhs, List.smul_sum, Function.comp_def, smul_smul, mul_assoc]

/-- Auxiliary: the normal equations of a list of days are the sums of those of each day. -/
lemma gram_rhs_flatten (days : List (List (Obs p))) :
    gram days.flatten = (days.map gram).sum ∧ rhs days.flatten = (days.map rhs).sum := by
  constructor <;> simp only [gram, rhs, List.map_flatten, List.sum_flatten, List.map_map] <;> rfl

theorem run_eq_aged (γ : ℝ) (days : List (List (Obs p))) : run γ days = (aged γ days).foldl learn empty := by
  rw [foldl_learn, aged, (gram_rhs_flatten _).1, (gram_rhs_flatten _).2]
  simp only [List.mapIdx_eq_ofFn, List.map_ofFn, List.sum_ofFn, Function.comp_apply, (gram_rhs_scale _ _).1,
    (gram_rhs_scale _ _).2, empty, zero_add]
  exact congrArg₂ Memory.mk (run_eq_batch γ days).1 (run_eq_batch γ days).2

/-! tight bound -/
lemma dotProduct_self_le_loss {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days)
    (d : Fin p → ℝ) : d ⬝ᵥ d ≤ loss γ days d := by
  refine le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hγ _) (List.sum_nonneg ?_))
  intro x hx
  obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
  exact mul_nonneg (hw _ (List.get_mem days i) o ho) (sq_nonneg _)

theorem coef_le_loss_zero {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (run γ days).coef ⬝ᵥ (run γ days).coef ≤ loss γ days 0 / 4 := by
  have h := dotProduct_self_le_loss hγ hw ((2 : ℝ) • (run γ days).coef)
  have hsymm : loss γ days ((2 : ℝ) • (run γ days).coef) = loss γ days 0 := by
    rw [loss_eq, loss_eq, ← mulVec_coef (run_posSemidef hγ hw)]
    simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, mulVec_zero, dotProduct_zero, zero_dotProduct]
    ring
  rw [hsymm] at h
  simp only [dotProduct_smul, smul_dotProduct, smul_eq_mul] at h
  linarith

theorem correction_sq_le {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) (φ : Fin p → ℝ) :
    (φ ⬝ᵥ (run γ days).coef) ^ 2 ≤ (run γ days).share φ * loss γ days 0 := by
  have hS := run_posSemidef hγ hw
  have hA := one_add_posDef hS
  set d := (run γ days).coef with hd
  set u := (1 + (run γ days).S)⁻¹ *ᵥ φ with hu
  have hAu : (1 + (run γ days).S) *ᵥ u = φ := mulVec_inv_mulVec hA φ
  have hAd : (1 + (run γ days).S) *ᵥ d = (run γ days).b := mulVec_coef hS
  have hsymm : u ⬝ᵥ (1 + (run γ days).S) *ᵥ d = φ ⬝ᵥ d := by
    rw [dotProduct_mulVec_symm hA.isHermitian, hAu, dotProduct_comm]
  -- Cauchy-Schwarz in the norm of `1 + S`: a square that is never negative has no positive discriminant
  have hdisc : discrim (φ ⬝ᵥ u) (-2 * (φ ⬝ᵥ d)) (d ⬝ᵥ (run γ days).b) ≤ 0 := by
    refine discrim_le_zero fun t => ?_
    have h : 0 ≤ (t • u - d) ⬝ᵥ (1 + (run γ days).S) *ᵥ (t • u - d) := by
      simpa using hA.posSemidef.dotProduct_mulVec_nonneg (t • u - d)
    simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
      hAu, hAd] at h
    rw [← hAd, hsymm, hAd, dotProduct_comm d φ, dotProduct_comm u φ] at h
    linarith
  have hloss : d ⬝ᵥ (run γ days).b ≤ loss γ days 0 := by
    have h := (dotProduct_star_self_nonneg d).trans (dotProduct_self_le_loss hγ hw d)
    have h0 := loss_eq γ days (0 : Fin p → ℝ)
    rw [loss_eq, hAd] at h
    simp only [mulVec_zero, dotProduct_zero, zero_dotProduct] at h0
    linarith
  have hs : 0 ≤ (run γ days).share φ := share_nonneg hS φ
  have := mul_le_mul_of_nonneg_left hloss hs
  rw [discrim] at hdisc
  have hshare : (run γ days).share φ = φ ⬝ᵥ u := rfl
  rw [hshare] at this ⊢
  nlinarith

/-! one hour -/
lemma eq_coef {m : Memory p} (hS : m.S.PosSemidef) {d : Fin p → ℝ} (h : (1 + m.S) *ᵥ d = m.b) : d = m.coef := by
  have hc := certificate hS d
  rw [h, sub_self, zero_dotProduct] at hc
  exact sub_eq_zero.1 (dotProduct_self_eq_zero.1 (le_antisymm hc (by simpa using dotProduct_star_self_nonneg (d - m.coef))))

theorem coef_learn {m : Memory p} (hS : m.S.PosSemidef) {o : Obs p} (ho : 0 ≤ o.weight) :
    (m.learn o).coef = m.coef +
      (o.weight * (o.resid - o.dir ⬝ᵥ m.coef) / (1 + o.weight * m.share o.dir)) • ((1 + m.S)⁻¹ *ᵥ o.dir) := by
  have hpos : 0 < 1 + o.weight * m.share o.dir := by linarith [mul_nonneg ho (share_nonneg hS o.dir)]
  have hS' : (m.learn o).S.PosSemidef := hS.add ((posSemidef_vecMulVec_self_star o.dir).smul ho)
  refine (eq_coef hS' ?_).symm
  have hd := mulVec_coef hS
  have hg := mulVec_inv_mulVec (one_add_posDef hS) o.dir
  simp only [learn, ← add_assoc]
  rw [add_mulVec, mulVec_add, mulVec_smul, hd, hg, smul_mulVec, mulVec_add, mulVec_smul, vecMulVec_mulVec,
    vecMulVec_mulVec, add_assoc]
  congr 1
  ext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  change _ + o.weight * (o.dir i * (o.dir ⬝ᵥ m.coef) + _ * (o.dir i * m.share o.dir)) = _
  field_simp
  ring

end MasterApprentice
