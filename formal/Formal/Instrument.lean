import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Sensitivity to the thermometer assigned to a station-hour

One latent temperature, one displacement, no matter how many forecasts target
it. The interval itself is assumed. No assertion about the distribution of the
true temperature inside that interval follows from a rounded observation.
-/

namespace Instrument
open Finset
noncomputable section
variable {I : Type} [Fintype I]

def squared (a b : I → ℝ) (y : ℝ) := ∑ i, ((a i - y)^2 - (b i - y)^2)
def movement (a b : I → ℝ) := ∑ i, (b i - a i)

theorem shift (a b : I → ℝ) (y d : ℝ) :
    squared a b (y+d) = squared a b y + 2 * d * movement a b := by
  unfold squared movement
  rw [mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem symmetric (a b : I → ℝ) (y d : ℝ) :
    (squared a b (y+d) + squared a b (y + (-d))) / 2 = squared a b y := by
  rw [shift,shift]
  ring

theorem bounds (a b : I → ℝ) {y r d : ℝ} (h : |d| ≤ r) :
    squared a b y - 2*r*|movement a b| ≤ squared a b (y+d) ∧
    squared a b (y+d) ≤ squared a b y + 2*r*|movement a b| := by
  have u : |d * movement a b| ≤ r*|movement a b| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right h (abs_nonneg _)
  obtain ⟨h₁,h₂⟩ := abs_le.mp u
  rw [shift]
  constructor <;> linarith

/-- A necessary and sufficient sign certificate at one site and hour. -/
theorem guaranteed (a b : I → ℝ) {y r : ℝ} (hr : 0 ≤ r) :
    (∀ d : ℝ, |d| ≤ r → 0 < squared a b (y+d)) ↔
    2*r*|movement a b| < squared a b y := by
  constructor
  · intro h
    rcases le_total 0 (movement a b) with hp|hn
    · have q := h (-r) (by rw [abs_neg,abs_of_nonneg hr])
      rw [shift] at q
      rw [abs_of_nonneg hp]
      linarith
    · have q := h r (by rw [abs_of_nonneg hr])
      rw [shift] at q
      rw [abs_of_nonpos hn]
      linarith
  · intro h d hd
    exact lt_of_lt_of_le (sub_pos.mpr h) (bounds a b hd).1

/-- Opposite changes cancel in the effect of a shared measurement error. -/
theorem zero_movement (a b : I → ℝ) (h : movement a b = 0) (y d : ℝ) :
    squared a b (y+d) = squared a b y := by rw [shift,h]; ring

def absolute (a b y : ℝ) := |a-y| - |b-y|

theorem lipschitz (a b y d : ℝ) : |absolute a b (y+d) - absolute a b y| ≤ 2*|d| := by
  have h (p : ℝ) : abs (|p-(y+d)| - |p-y|) ≤ |d| := by
    have k := abs_abs_sub_abs_le_abs_sub (p-(y+d)) (p-y)
    rw [show p-(y+d)-(p-y) = -d by ring,abs_neg] at k
    exact k
  obtain ⟨ha,hb⟩ := abs_le.mp (h a)
  obtain ⟨hc,hd⟩ := abs_le.mp (h b)
  unfold absolute
  apply abs_le.mpr
  constructor <;> linarith

theorem stable_hit {p y r d t : ℝ} (hr : |d| ≤ r) (h : |p-y| + r ≤ t) :
    |p-(y+d)| ≤ t := by
  rw [show p-(y+d) = (p-y)+(-d) by ring]
  have k := abs_add_le (p-y) (-d)
  rw [abs_neg] at k
  linarith

theorem stable_miss {p y r d t : ℝ} (hr : |d| ≤ r) (h : t+r < |p-y|) :
    t < |p-(y+d)| := by
  have k := abs_add_le (p-(y+d)) d
  rw [show p-(y+d)+d = p-y by ring] at k
  linarith

end
end Instrument
