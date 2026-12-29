import Formal
/-! Auditor: what the statements do NOT say, each point checked by Lean. Nothing here belongs to the project. -/
open MeasureTheory Matrix ProbabilityTheory
open MasterApprentice MasterApprentice.Memory

namespace Audit

section
variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

/-- `mse` is always a genuine integral, never the value 0 that Lean gives to a non-integrable function. -/
theorem mse_integrable (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    Integrable (fun ω => ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2) μ := by
  have hr : ∀ i, MemLp (W.resid i) 2 μ := fun i =>
    (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (W.dir i k)).add (W.e_mem i)
  exact ((memLp_finsetSum _ fun i _ => (hr i).const_mul (a i)).sub
    (memLp_finsetSum _ fun k _ => (W.d_mem k).const_mul (φ k))).integrable_sq

/-- Expected squared error against a NEW observation whose noise `e₀` has variance `v` and is uncorrelated with the
station and with the past noise: `v + share`, a sum. -/
theorem new_hour_error (φ : Fin p → ℝ) (ω₀ : Ω) {e₀ : Ω → ℝ} {v : ℝ} (h₀ : MemLp e₀ 2 μ)
    (hv : ∫ ω, e₀ ω * e₀ ω ∂μ = v) (hd : ∀ k, ∫ ω, W.d k ω * e₀ ω ∂μ = 0) (he : ∀ i, ∫ ω, W.e i ω * e₀ ω ∂μ = 0) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - (W.truth φ ω + e₀ ω)) ^ 2 ∂μ = v + (W.memory ω₀).share φ := by
  have h := World.integral_sq_sum (μ := μ) (X := Sum.elim (Sum.elim W.d W.e) fun _ : Unit => e₀)
    (v := Sum.elim (Sum.elim (fun _ => 1) W.noise) fun _ => v)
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
      · simpa using hv)
    (Sum.elim (Sum.elim (fun k => (∑ i, W.best φ i * W.dir i k) - φ k) (W.best φ)) fun _ => -1)
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, one_mul, Finset.univ_unique, Finset.sum_singleton] at h
  rw [← W.stated_uncertainty_is_true φ ω₀, W.mse_eq]
  have hE : ∀ ω, φ ⬝ᵥ (W.memory ω).coef - (W.truth φ ω + e₀ ω) =
      ∑ k, ((∑ i, W.best φ i * W.dir i k) - φ k) * W.d k ω + ∑ i, W.best φ i * W.e i ω + -1 * e₀ ω := fun ω => by
    rw [W.apprentice_eq_best]
    simp only [World.resid, World.truth, mul_add, Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib,
      Finset.mul_sum, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
    ring
  simp_rw [hE, h]
  ring

/-- The program states `v * (1 + share)`. It agrees with the true `v + share` only when `v = 1` or `share = 0`. -/
theorem program_variance_iff (v s : ℝ) : v * (1 + s) = v + s ↔ v = 1 ∨ s = 0 := by
  constructor
  · intro h
    have : (v - 1) * s = 0 := by linarith
    rcases mul_eq_zero.1 this with h | h
    · exact .inl (by linarith)
    · exact .inr h
  · rintro (h | h) <;> subst h <;> ring

/-- With less noise than one unit the program is too sure of itself. -/
theorem program_variance_too_small {v s : ℝ} (hv : v < 1) (hs : 0 < s) : v * (1 + s) < v + s := by nlinarith

end

/-- A world with one direction, one past hour of noise variance 4 and four equally likely cases. -/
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

/-- The best LINEAR use of the past still has expected squared error 4/5 ... -/
theorem coins_mse : coins.mse (coins.best 1) 1 = 4 / 5 := by
  rw [coins.mse_eq]
  simp [coins_best]
  simp [coins]
  norm_num

/-- ... while a rule that is not linear in the same past is always exactly right. -/
theorem nonlinear_can_win : ∃ g : ℝ → ℝ, ∀ ω, g (coins.resid 0 ω) = coins.truth 1 ω := by
  refine ⟨fun r => if r = 3 ∨ r = -1 then 1 else -1, ?_⟩
  rintro ⟨a, b⟩
  cases a <;> cases b <;> norm_num [World.resid, World.truth, coins]

/-- `le_global_model` is about the average: in one of the four equally likely cases the apprentice is worse. -/
theorem worse_in_some_case : ∃ ω, (0 - coins.truth 1 ω) ^ 2 < (1 ⬝ᵥ (coins.memory ω).coef - coins.truth 1 ω) ^ 2 := by
  refine ⟨(true, false), ?_⟩
  rw [coins.apprentice_eq_best]
  simp [coins_best]
  norm_num [World.resid, World.truth, coins]

/-- Nothing bounds the correction by itself: one hour with a wrong reading `r` moves the coefficient by `r / 2`. -/
theorem outlier (r : ℝ) : ((empty : Memory 1).learn ⟨1, 1, r⟩).coef 0 = r / 2 := by
  simp [coef, learn, empty, mulVec, dotProduct, vecMulVec]
  ring

/-- "More data never hurts" is not true from one day to the next: a day without observations makes `share` larger. -/
theorem next_day_can_be_worse : (⟨1, 0⟩ : Memory 1).share 1 < ((⟨1, 0⟩ : Memory 1).day (1 / 2) []).share 1 := by
  simp [share, day, fade, dotProduct, mulVec]
  norm_num

end Audit

#print axioms Audit.mse_integrable
#print axioms Audit.new_hour_error
#print axioms Audit.program_variance_iff
#print axioms Audit.coins_mse
#print axioms Audit.nonlinear_can_win
#print axioms Audit.worse_in_some_case
#print axioms Audit.outlier
#print axioms Audit.next_day_can_be_worse
