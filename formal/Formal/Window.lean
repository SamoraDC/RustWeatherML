import Formal.DecisionScore
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Positivity

/-!
# Logical compatibility of probabilities of weather events over nested time windows

A finite sample space suffices for the two bounds. Weights need not factorize.
These bounds concern the *same* event, issue and information set. With estimated
slot probabilities the projection can increase Brier risk.
-/

namespace ForecastWindow
noncomputable section
open Finset
variable {Ω I : Type} [Fintype Ω] [Fintype I]

def mass (p x : Ω → ℝ) : ℝ := ∑ w, p w * x w

/-- A contained event supplies a lower bound. -/
theorem inclusion (p day part : Ω → ℝ) (hp : ∀ w, 0 ≤ p w)
    (h : ∀ w, part w ≤ day w) : mass p part ≤ mass p day :=
  sum_le_sum fun w _ => mul_le_mul_of_nonneg_left (h w) (hp w)

/-- This sum requires a cover. Independence and mutual exclusion are unnecessary. -/
theorem cover (p day : Ω → ℝ) (part : I → Ω → ℝ)
    (hp : ∀ w, 0 ≤ p w) (h : ∀ w, day w ≤ ∑ i, part i w) :
    mass p day ≤ ∑ i, mass p (part i) := by
  unfold mass
  rw [sum_comm (s := (univ : Finset I))]
  refine sum_le_sum ?_
  intro w _
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (h w) (hp w)

/-- Projection used for the day probability when no gaps remain in the cover. -/
def project (lo hi q : ℝ) := max lo (min q hi)

theorem bounds {lo hi : ℝ} (h : lo ≤ hi) (q : ℝ) :
    lo ≤ project lo hi q ∧ project lo hi q ≤ hi :=
  ⟨le_max_left _ _,max_le h (min_le_right _ _)⟩

theorem unchanged {lo hi p : ℝ} (a : lo ≤ p) (b : p ≤ hi) : project lo hi p = p := by
  simp [project,min_eq_left b,max_eq_right a]

/-- An observable signal of risk even before the observation arrives. A projection
of size δ certifies a raw probability error of at least δ, *if the bounds hold*. -/
theorem risk_before_observation {lo hi p : ℝ} (a : lo ≤ p) (b : p ≤ hi) (q : ℝ) :
    (q-project lo hi q)^2 + DecisionScore.risk p (project lo hi q) ≤ DecisionScore.risk p q := by
  have h : 0 ≤ (q-project lo hi q) * (project lo hi q-p) := by
    rcases le_total q lo with h|h
    · rw [project,min_eq_left (h.trans (a.trans b)),max_eq_left h]
      exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h) (sub_nonpos.mpr a)
    · rcases le_total q hi with k|k
      · rw [unchanged h k,sub_self,zero_mul]
      · rw [project,min_eq_right k,max_eq_right (a.trans b)]
        exact mul_nonneg (sub_nonneg.mpr k) (sub_nonneg.mpr b)
  unfold DecisionScore.risk
  nlinarith

/-- A remaining unobserved interval may contain the only rain.
Forcing an incomplete sum of zero onto an otherwise exact forecast hurts. -/
theorem gap_is_not_a_cover :
    DecisionScore.risk 1 1 < DecisionScore.risk 1 (project 0 0 1) := by
  simp [project,DecisionScore.risk]

/-- Even with a cover, an inaccurate lower endpoint can move an ideal forecast. -/
theorem misspecified_slot :
    DecisionScore.risk 0 0 < DecisionScore.risk 0 (project 1 1 0) := by
  simp [project,DecisionScore.risk]

end
end ForecastWindow
