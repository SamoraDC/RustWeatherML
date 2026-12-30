import Formal
/-! Auditor: the bridge that is missing between Apprentice.lean (which forgets) and Optimality.lean (which does not). -/
open MeasureTheory Matrix
open MasterApprentice MasterApprentice.Memory

namespace Audit

variable {p : ℕ}

/-- The whole archive as one list of hours whose weights already carry their age. -/
def aged (γ : ℝ) (days : List (List (Obs p))) : List (Obs p) :=
  days.foldl (fun l hours => (l.map fun o => { o with weight := γ * o.weight }) ++ hours) []

/-- Forgetting a memory is the same as having learned every hour with `γ` times its weight. -/
lemma fade_foldl (γ : ℝ) (l : List (Obs p)) (m : Memory p) : (l.foldl learn m).fade γ =
    (l.map fun o => { o with weight := γ * o.weight }).foldl learn (m.fade γ) := by
  induction l generalizing m with
  | nil => rfl
  | cons o l ih =>
    simp only [List.foldl_cons, List.map_cons, ih]
    congr 1
    simp only [fade, learn, smul_add, smul_smul, mul_assoc]

/-- The apprentice that forgets = the apprentice of `World.memory` fed with aged weights. -/
theorem run_eq_aged (γ : ℝ) (days : List (List (Obs p))) : run γ days = (aged γ days).foldl learn empty := by
  induction days using List.reverseRecOn with
  | nil => rfl
  | append_singleton days today ih =>
    have he : (empty : Memory p).fade γ = empty := by simp [empty, fade]
    rw [run_append, day, ih, fade_foldl, he]
    simp only [aged, List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- So the optimality theorems speak about the apprentice that forgets only for a world whose noise variances are
`1 / (weight * γ ^ age)`: noise that grows with the age of the hour, not a station that drifts. -/
theorem forgetting_is_optimal_only_if {n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ) (γ : ℝ)
    (days : Ω → List (List (Obs p))) (h : ∀ ω, W.hours ω = aged γ (days ω)) (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (run γ (days ω)).coef - W.truth φ ω) ^ 2 ∂μ ≤ W.mse a φ := by
  have hm : ∀ ω, run γ (days ω) = W.memory ω := fun ω => by rw [run_eq_aged, ← h, World.memory]
  simpa only [hm, World.mse, World.apprentice_eq_best] using W.best_is_optimal a φ

/-- `issue` with the delay as a parameter: the program uses 2, 3 and 4 for forecasts one, two and three days ahead. -/
noncomputable def issueAt (delay : ℕ) (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) : ℝ :=
  (run γ (days.take (D + 1 - delay))).forecast f φ

/-- The project's `issue` is the case of a forecast one day ahead. -/
theorem issue_eq (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) :
    issue γ days D f φ = issueAt 2 γ days D f φ := by
  rw [issue, issueAt, show D + 1 - 2 = D - 1 by omega]

/-- No look-ahead of the memory for any delay of at least one day. -/
theorem causalAt (delay : ℕ) (γ : ℝ) {days days' : List (List (Obs p))} {D : ℕ}
    (h : ∀ i, i + delay ≤ D → days[i]? = days'[i]?) (f : ℝ) (φ : Fin p → ℝ) :
    issueAt delay γ days D f φ = issueAt delay γ days' D f φ := by
  have : days.take (D + 1 - delay) = days'.take (D + 1 - delay) := by
    refine List.ext_getElem? fun i => ?_
    rw [List.getElem?_take, List.getElem?_take]
    split_ifs with hi
    · exact h i (by omega)
    · rfl
  rw [issueAt, issueAt, this]

/-- A bound on the coefficients that does not grow with the number of hours alone: the discounted squared errors. -/
theorem coef_le_loss_zero {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (run γ days).coef ⬝ᵥ (run γ days).coef ≤ loss γ days 0 := by
  have h1 : loss γ days (run γ days).coef ≤ loss γ days 0 := by
    by_cases h : (0 : Fin p → ℝ) = (run γ days).coef
    · rw [← h]
    · exact (coef_unique_minimiser hγ hw h).le
  refine le_trans ?_ h1
  rw [loss]
  refine le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hγ _) (List.sum_nonneg ?_))
  intro x hx
  obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
  exact mul_nonneg (hw _ (List.get_mem days i) o ho) (sq_nonneg _)

end Audit

#print axioms Audit.run_eq_aged
#print axioms Audit.forgetting_is_optimal_only_if
#print axioms Audit.issue_eq
#print axioms Audit.causalAt
#print axioms Audit.coef_le_loss_zero
