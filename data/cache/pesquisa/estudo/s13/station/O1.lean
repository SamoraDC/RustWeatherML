import Mathlib.Probability.UniformOn
import Formal.Optimality

open MeasureTheory Matrix
namespace MasterApprentice
namespace World
variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

/-- The same for hours that enter the memory with other weights `v`. -/
noncomputable def rule (v : Fin n → ℝ) (φ : Fin p → ℝ) (i : Fin n) : ℝ :=
  v i * (W.dir i ⬝ᵥ (1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ)

theorem memLp_resid (i : Fin n) : MemLp (W.resid i) 2 μ :=
  (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (W.dir i k)).add (W.e_mem i)

theorem memLp_error (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    MemLp (fun ω => (∑ i, a i * W.resid i ω) - W.truth φ ω) 2 μ :=
  (memLp_finsetSum _ fun i _ => (W.memLp_resid i).const_mul (a i)).sub
    (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (φ k))

theorem mse_integrable (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    Integrable (fun ω => ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2) μ := (W.memLp_error a φ).integrable_sq

theorem rule_precision_posDef {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) :
    (1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  one_add_posDef <| posSemidef_sum _ fun j _ => (posSemidef_vecMulVec_self_star (W.dir j)).smul (hv j)

theorem foldl_ofFn_eq (v r : Fin n → ℝ) :
    (List.ofFn fun i => (⟨W.dir i, v i, r i⟩ : Obs p)).foldl Memory.learn Memory.empty =
      ⟨∑ j, v j • vecMulVec (W.dir j) (W.dir j), ∑ j, (v j * r j) • W.dir j⟩ := by
  simp only [foldl_learn, gram, rhs, Memory.empty, List.map_ofFn, List.sum_ofFn, Function.comp_apply, zero_add]

theorem correction_eq_rule {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) (r : Fin n → ℝ) (φ : Fin p → ℝ) :
    φ ⬝ᵥ ((List.ofFn fun i => (⟨W.dir i, v i, r i⟩ : Obs p)).foldl Memory.learn Memory.empty).coef =
      ∑ i, W.rule v φ i * r i := by
  rw [foldl_ofFn_eq, Memory.coef, gain_eq_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [rule, dotProduct_mulVec_symm (W.rule_precision_posDef hv).isHermitian.inv]
  ring

theorem rule_gap {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i) (φ : Fin p → ℝ) :
    ∑ i, W.rule v φ i • W.dir i = φ - (1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ := by
  have h := mulVec_inv_mulVec (W.rule_precision_posDef hv) φ
  rw [add_mulVec, one_mulVec, sum_mulVec] at h
  rw [eq_sub_iff_add_eq', ← h]
  congr 1
  · rw [h]
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [h, smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, smul_smul, rule]

theorem rule_optimal_only_if {v : Fin n → ℝ} (hv : ∀ i, 0 ≤ v i)
    (h : ∀ φ, W.mse (W.rule v φ) φ ≤ W.mse (W.best φ) φ) {i : Fin n} (hi : W.dir i ≠ 0) : v i = (W.noise i)⁻¹ := by
  have hn : ∀ i, 0 ≤ (W.noise i)⁻¹ := fun i => inv_nonneg.2 (W.noise_pos i).le
  -- `best` is the only optimal rule, so the two rules are the same for every `φ`
  have heq : ∀ φ, W.rule v φ = W.rule (fun i => (W.noise i)⁻¹) φ := fun φ => by
    by_contra hne
    exact (W.best_is_unique hne).not_ge (h φ)
  -- then the two systems have the same solution for every `φ`; take the `φ` whose solution is the direction of hour `i`
  set P := 1 + ∑ j, v j • vecMulVec (W.dir j) (W.dir j) with hP
  have hsol : P⁻¹ *ᵥ (P *ᵥ W.dir i) = W.dir i := by
    rw [mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det P).1 (W.rule_precision_posDef hv).isUnit), one_mulVec]
  have hgap := (W.rule_gap hv (P *ᵥ W.dir i)).symm.trans (by rw [heq]) |>.trans (W.rule_gap hn (P *ᵥ W.dir i))
  have hrule := congrFun (heq (P *ᵥ W.dir i)) i
  rw [sub_right_inj, ← hP, hsol] at hgap
  rw [rule, rule, ← hP, hsol, ← hgap] at hrule
  exact mul_right_cancel₀ (dotProduct_self_eq_zero.not.2 hi) hrule

end World
end MasterApprentice
