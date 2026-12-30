import Mathlib.Probability.UniformOn
import Formal.Optimality
import Formal.Coverage

open MeasureTheory Matrix ProbabilityTheory

theorem average_two (a b y : ℝ) : (|a - y| + |b - y|) / 2 - |(a + b) / 2 - y| =
    if (a - y) * (b - y) < 0 then min |a - y| |b - y| else 0 := by
  rw [show (a + b) / 2 - y = ((a - y) + (b - y)) / 2 by ring, abs_div, abs_two]
  generalize a - y = u
  generalize b - y = v
  split_ifs with huv
  · rcases mul_neg_iff.1 huv with ⟨hu, hv⟩ | ⟨hu, hv⟩ <;> rcases le_total 0 (u + v) with h | h
    · rw [abs_of_pos hu, abs_of_neg hv, abs_of_nonneg h, min_eq_right (by linarith)]
      ring
    · rw [abs_of_pos hu, abs_of_neg hv, abs_of_nonpos h, min_eq_left (by linarith)]
      ring
    · rw [abs_of_neg hu, abs_of_pos hv, abs_of_nonneg h, min_eq_left (by linarith)]
      ring
    · rw [abs_of_neg hu, abs_of_pos hv, abs_of_nonpos h, min_eq_right (by linarith)]
      ring
  · rcases mul_nonneg_iff.1 (not_lt.1 huv) with ⟨hu, hv⟩ | ⟨hu, hv⟩
    · rw [abs_of_nonneg hu, abs_of_nonneg hv, abs_of_nonneg (add_nonneg hu hv), sub_self]
    · rw [abs_of_nonpos hu, abs_of_nonpos hv, abs_of_nonpos (add_nonpos hu hv)]
      ring

namespace Limits

open MasterApprentice MasterApprentice.Memory

theorem integral_sq_sum_cov {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {ι : Type*} [Fintype ι] {X : ι → Ω → ℝ}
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

theorem first_variance_iff (v s : ℝ) : v * (1 + s) = v + s ↔ v = 1 ∨ s = 0 := by
  rw [mul_add, mul_one, add_right_inj]
  exact mul_eq_right₀' v s
where mul_eq_right₀' (v s : ℝ) : v * s = s ↔ v = 1 ∨ s = 0 := by
        constructor
        · intro h
          have h' : (v - 1) * s = 0 := by linarith
          exact (mul_eq_zero.1 h').imp_left sub_eq_zero.1
        · rintro (h | h) <;> simp [h]

theorem correlated_hours {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {d e₁ e₂ : Ω → ℝ} {ρ : ℝ}
    (hd : MemLp d 2 μ) (h₁ : MemLp e₁ 2 μ) (h₂ : MemLp e₂ 2 μ) (hdd : ∫ ω, d ω * d ω ∂μ = 1)
    (h₁₁ : ∫ ω, e₁ ω * e₁ ω ∂μ = 1) (h₂₂ : ∫ ω, e₂ ω * e₂ ω ∂μ = 1) (hd₁ : ∫ ω, d ω * e₁ ω ∂μ = 0)
    (hd₂ : ∫ ω, d ω * e₂ ω ∂μ = 0) (h₁₂ : ∫ ω, e₁ ω * e₂ ω ∂μ = ρ) (ω₀ : Ω) :
    ∫ ω, (1 ⬝ᵥ (((empty : Memory 1).learn ⟨1, 1, d ω + e₁ ω⟩).learn ⟨1, 1, d ω + e₂ ω⟩).coef - d ω) ^ 2 ∂μ =
      (((empty : Memory 1).learn ⟨1, 1, d ω₀ + e₁ ω₀⟩).learn ⟨1, 1, d ω₀ + e₂ ω₀⟩).share 1 + 2 * ρ / 9 := by
  have h := integral_sq_sum_cov (μ := μ) (X := ![d, e₁, e₂]) (by simp [Fin.forall_fin_succ, hd, h₁, h₂])
    ![-1 / 3, 1 / 3, 1 / 3]
  simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, hdd, h₁₁, h₂₂, hd₁, hd₂,
    h₁₂, mul_comm (e₁ _) (d _), mul_comm (e₂ _) (d _), mul_comm (e₂ _) (e₁ _)] at h
  have hE : ∀ ω, 1 ⬝ᵥ (((empty : Memory 1).learn ⟨1, 1, d ω + e₁ ω⟩).learn ⟨1, 1, d ω + e₂ ω⟩).coef - d ω =
      -1 / 3 * d ω + 1 / 3 * e₁ ω + 1 / 3 * e₂ ω := fun ω => by
    simp [coef, learn, empty, mulVec, dotProduct, vecMulVec]
    ring
  simp_rw [hE, h]
  simp [share, learn, empty, mulVec, dotProduct, vecMulVec]
  ring

theorem correlated_hours_exist {ρ : ℝ} (hρ : ρ ^ 2 ≤ 1) :
    ∃ d e₁ e₂ : Bool × Bool × Bool → ℝ,
      (∫ ω, d ω * d ω ∂(uniformOn Set.univ) = 1) ∧ (∫ ω, e₁ ω * e₁ ω ∂(uniformOn Set.univ) = 1) ∧
      (∫ ω, e₂ ω * e₂ ω ∂(uniformOn Set.univ) = 1) ∧ (∫ ω, d ω * e₁ ω ∂(uniformOn Set.univ) = 0) ∧
      (∫ ω, d ω * e₂ ω ∂(uniformOn Set.univ) = 0) ∧ (∫ ω, e₁ ω * e₂ ω ∂(uniformOn Set.univ) = ρ) := by
  have hs : √(1 - ρ ^ 2) ^ 2 = 1 - ρ ^ 2 := Real.sq_sqrt (by linarith)
  let s : Bool → ℝ := fun b => if b then 1 else -1
  refine ⟨fun ω => s ω.1, fun ω => s ω.2.1, fun ω => ρ * s ω.2.1 + √(1 - ρ ^ 2) * s ω.2.2, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    rw [integral_fintype .of_finite] <;>
    simp [Fintype.sum_prod_type, measureReal_def, uniformOn_univ, s] <;> ring_nf <;> simp [hs] <;> ring

theorem all_misses_on_hard_rounds (k : ℕ) :
    let score : ℕ → ℝ := fun t => if Even t then 0 else 2
    Coverage.miss (Coverage.size 1 (1 / 2) 1 0 score (2 * k)) (score (2 * k)) = 0 ∧
      Coverage.miss (Coverage.size 1 (1 / 2) 1 0 score (2 * k + 1)) (score (2 * k + 1)) = 1 := by
  intro score
  have heven : ∀ k, score (2 * k) = 0 := fun k => by simp [score]
  have hodd : ∀ k, score (2 * k + 1) = 2 := fun k => by simp [score]
  have hstep : ∀ k, Coverage.size 1 (1 / 2) 1 0 score (2 * k) = 1 → Coverage.size 1 (1 / 2) 1 0 score (2 * k + 1) = 1 / 2 := by
    intro k h
    rw [Coverage.size_succ, h]
    simp only [Nat.zero_le, if_true, Nat.sub_zero, h, heven, Coverage.miss]
    norm_num
  have h : ∀ k, Coverage.size 1 (1 / 2) 1 0 score (2 * k) = 1 := by
    intro k
    induction k with
    | zero => simp [Coverage.size]
    | succ k ih =>
      rw [show 2 * (k + 1) = 2 * k + 1 + 1 by ring, Coverage.size_succ]
      simp only [Nat.zero_le, if_true, Nat.sub_zero, hstep k ih, hodd, Coverage.miss]
      norm_num
  rw [h k, hstep k (h k), heven, hodd]
  constructor <;> simp [Coverage.miss]

end Limits
