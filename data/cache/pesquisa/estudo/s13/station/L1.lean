import Mathlib.Probability.UniformOn
import Formal.Optimality

open MeasureTheory Matrix ProbabilityTheory

namespace Limits

open MasterApprentice MasterApprentice.Memory

/-- four cases -/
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

lemma coins_best : coins.best 1 0 = 1 / 5 := by
  simp [World.best, coins, dotProduct, mulVec, vecMulVec]
  norm_num

theorem coins_mse : coins.mse (coins.best 1) 1 = 4 / 5 := by
  rw [coins.mse_eq]
  simp [coins_best]
  simp [coins]
  norm_num

theorem nonlinear_can_win : ∃ g : ℝ → ℝ, ∀ ω, g (coins.resid 0 ω) = coins.truth 1 ω := by
  refine ⟨fun r => if r = 3 ∨ r = -1 then 1 else -1, ?_⟩
  rintro ⟨a, b⟩
  cases a <;> cases b <;> norm_num [World.resid, World.truth, coins]

theorem worse_in_some_case : ∃ ω, (0 - coins.truth 1 ω) ^ 2 < (1 ⬝ᵥ (coins.memory ω).coef - coins.truth 1 ω) ^ 2 := by
  refine ⟨(true, false), ?_⟩
  rw [coins.apprentice_eq_best]
  simp [coins_best]
  norm_num [World.resid, World.truth, coins]

theorem offset_can_win : ∃ W : World 1 0 (Measure.dirac ()),
    ∫ ω, (1 + (∑ i, (0 : Fin 0 → ℝ) i * W.resid i ω) - W.truth 1 ω) ^ 2 ∂(Measure.dirac ()) < W.mse (W.best 1) 1 := by
  refine ⟨⟨fun i => i.elim0, fun i => i.elim0, fun i => i.elim0, fun _ _ => 1, fun i => i.elim0, fun _ => memLp_const 1,
    fun i => i.elim0, fun j k => by simp [Subsingleton.elim j k], fun i => i.elim0, fun _ i => i.elim0⟩, ?_⟩
  simp [World.truth, World.mse]

theorem outlier (f r : ℝ) : ((empty : Memory 1).learn ⟨1, 1, r⟩).forecast f 1 = f + r / 2 := by
  simp [forecast, coef, learn, empty, mulVec, dotProduct, vecMulVec]
  ring

theorem more_data_can_hurt (f : ℝ) {r : ℝ} (hr : r ≠ 0) :
    ((empty : Memory 1).learn ⟨1, 1, r⟩).share 1 < (empty : Memory 1).share 1 ∧
      |(empty : Memory 1).forecast f 1 - f| < |((empty : Memory 1).learn ⟨1, 1, r⟩).forecast f 1 - f| := by
  constructor
  · simp [share, learn, empty, mulVec, dotProduct, vecMulVec]
    norm_num
  · rw [outlier]
    simp [forecast, coef, empty, hr]

theorem next_day_can_be_worse :
    (⟨1, 0⟩ : Memory 1).share 1 = 1 / 2 ∧ ((⟨1, 0⟩ : Memory 1).day (1 / 2) []).share 1 = 2 / 3 := by
  constructor <;> simp [share, day, fade, dotProduct, mulVec] <;> norm_num

theorem first_variance_iff (v s : ℝ) : v * (1 + s) = v + s ↔ v = 1 ∨ s = 0 := by
  rw [mul_add, mul_one, add_right_inj, mul_eq_right₀']
  sorry

theorem average_can_lose : ∃ a b y : ℝ, |a - y| < |(a + b) / 2 - y| := ⟨0, 2, 0, by norm_num⟩

theorem average_two (a b y : ℝ) : (|a - y| + |b - y|) / 2 - |(a + b) / 2 - y| =
    if (a - y) * (b - y) < 0 then min |a - y| |b - y| else 0 := by
  grind

/-- Two hours -/
theorem correlated_hours {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {d e₁ e₂ : Ω → ℝ} {ρ : ℝ}
    (hd : MemLp d 2 μ) (h₁ : MemLp e₁ 2 μ) (h₂ : MemLp e₂ 2 μ) (hdd : ∫ ω, d ω * d ω ∂μ = 1)
    (h₁₁ : ∫ ω, e₁ ω * e₁ ω ∂μ = 1) (h₂₂ : ∫ ω, e₂ ω * e₂ ω ∂μ = 1) (hd₁ : ∫ ω, d ω * e₁ ω ∂μ = 0)
    (hd₂ : ∫ ω, d ω * e₂ ω ∂μ = 0) (h₁₂ : ∫ ω, e₁ ω * e₂ ω ∂μ = ρ) (ω₀ : Ω) :
    ∫ ω, (1 ⬝ᵥ (((empty : Memory 1).learn ⟨1, 1, d ω + e₁ ω⟩).learn ⟨1, 1, d ω + e₂ ω⟩).coef - d ω) ^ 2 ∂μ =
      (((empty : Memory 1).learn ⟨1, 1, d ω₀ + e₁ ω₀⟩).learn ⟨1, 1, d ω₀ + e₂ ω₀⟩).share 1 + 2 * ρ / 9 := by
  have hs : (((empty : Memory 1).learn ⟨1, 1, d ω₀ + e₁ ω₀⟩).learn ⟨1, 1, d ω₀ + e₂ ω₀⟩).share 1 = 1 / 3 := by
    simp [share, learn, empty, mulVec, dotProduct, vecMulVec]
    norm_num
  have hE : ∀ ω, (1 ⬝ᵥ (((empty : Memory 1).learn ⟨1, 1, d ω + e₁ ω⟩).learn ⟨1, 1, d ω + e₂ ω⟩).coef - d ω) ^ 2 =
      (1 / 9) * (d ω * d ω) + (1 / 9) * (e₁ ω * e₁ ω) + (1 / 9) * (e₂ ω * e₂ ω) + (-2 / 9) * (d ω * e₁ ω) +
        (-2 / 9) * (d ω * e₂ ω) + (2 / 9) * (e₁ ω * e₂ ω) := fun ω => by
    simp [coef, learn, empty, mulVec, dotProduct, vecMulVec]
    ring
  have i₁ := (hd.integrable_mul hd).const_mul (1 / 9)
  have i₂ := (h₁.integrable_mul h₁).const_mul (1 / 9)
  have i₃ := (h₂.integrable_mul h₂).const_mul (1 / 9)
  have i₄ := (hd.integrable_mul h₁).const_mul (-2 / 9)
  have i₅ := (hd.integrable_mul h₂).const_mul (-2 / 9)
  have i₆ := (h₁.integrable_mul h₂).const_mul (2 / 9)
  simp only [Pi.mul_apply] at i₁ i₂ i₃ i₄ i₅ i₆
  simp_rw [hE]
  rw [integral_add (((((i₁.add i₂).add i₃).add i₄).add i₅)) i₆]
  sorry

end Limits
