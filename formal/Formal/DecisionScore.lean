import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# What is measured by correction and trajectory event scores?

Probabilities below are conditional on the same fixed information and anchor.
A candidate cannot choose the events after giving its forecast.
-/

namespace DecisionScore
noncomputable section

def risk (p q : ℝ) := p * (1-q)^2 + (1-p)*q^2

theorem brier_regret (p q : ℝ) : risk p q - risk p p = (q-p)^2 := by
  unfold risk
  ring

def correction (cold warm a b : ℝ) := (risk cold a + risk warm b)/2

theorem correction_regret (cold warm a b : ℝ) :
    correction cold warm a b - correction cold warm cold warm =
    ((a-cold)^2 + (b-warm)^2)/2 := by
  unfold correction risk
  ring

theorem identifiability (cold warm a b : ℝ) :
    correction cold warm a b = correction cold warm cold warm ↔ a = cold ∧ b = warm := by
  constructor
  · intro h
    have eq := correction_regret cold warm a b
    have x : (a-cold)^2 = 0 := by linarith [sq_nonneg (a-cold), sq_nonneg (b-warm)]
    have y : (b-warm)^2 = 0 := by linarith [sq_nonneg (b-warm)]
    exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp x), sub_eq_zero.mp (sq_eq_zero_iff.mp y)⟩
  · rintro ⟨rfl,rfl⟩
    rfl

/-- Adding the event term to any strictly proper loss with positive regret
preserves strictness for the same forecast problem. -/
theorem retain_strict {score best : ℝ} (h : best < score) (cold warm a b : ℝ) :
    best + correction cold warm cold warm < score + correction cold warm a b := by
  linarith [correction_regret cold warm a b, sq_nonneg (a-cold), sq_nonneg (b-warm)]

/-- If the event is allowed to change, an uninformative forecast of a much rarer
event can score better than the exact probability of a different event. -/
theorem change_of_question : risk 0 0 < risk (1/2) (1/2) := by
  unfold risk
  linarith

def hot (t : Fin 24 → ℝ) : Prop := ∃ i, 30 ≤ t i
def cold (t : Fin 24 → ℝ) : Prop := ∃ i, t i < 10
def cooling (t : Fin 24 → ℝ) : Prop := ∃ i j, j.val = i.val+3 ∧ 3 ≤ t i - t j

theorem same_events_different_paths :
    ∃ x y : Fin 24 → ℝ, x ≠ y ∧ (hot x ↔ hot y) ∧ (cold x ↔ cold y) ∧ (cooling x ↔ cooling y) := by
  refine ⟨fun _ => 19, fun _ => 21, ?_, ?_, ?_, ?_⟩
  · intro h
    have a : (19:ℝ) = 21 := congrFun h 0
    linarith
  · constructor <;> rintro ⟨i,hi⟩ <;> dsimp at hi <;> exfalso <;> linarith
  · constructor <;> rintro ⟨i,hi⟩ <;> dsimp at hi <;> exfalso <;> linarith
  · constructor <;> rintro ⟨i,j,_,hj⟩ <;> dsimp at hj <;> exfalso <;> linarith

end
end DecisionScore
