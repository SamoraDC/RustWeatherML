import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic

example (s x : ℝ) (h1 : 0 < 1 - s) (h2 : 0 < 1 + s * x) :
    x / (1 + s * x) - (x - (-(-1 / (1 - s)) - 1) * x ^ 2) = s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + s * x)) := by
  have h3 := h2.ne'
  field_simp
  ring

example (s x : ℝ) (h1 : 0 < 1 - s) (h2 : 0 < 1 + s * x) :
    x / (1 + s * x) - (x - (-(-1 / (1 - s)) - 1) * x ^ 2) = s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + s * x)) := by
  have h3 : 1 + x * s ≠ 0 := by rw [mul_comm]; exact h2.ne'
  field_simp
  ring

example (s x : ℝ) (h1 : 0 < 1 - s) (h2 : 0 < 1 + s * x) :
    x / (1 + s * x) - (x - (-(-1 / (1 - s)) - 1) * x ^ 2) = s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + s * x)) := by
  field_simp
  trace_state
  ring

example (s x : ℝ) (h1 : 0 < 1 - s) (h2 : 0 < 1 + s * x) :
    x / (1 + s * x) - (x - (-(-1 / (1 - s)) - 1) * x ^ 2) = s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + s * x)) := by
  field

example (s x : ℝ) (h1 : 0 < 1 - s) (h2 : 0 < 1 + x * s) :
    x / (1 + x * s) - (x - (-(-1 / (1 - s)) - 1) * x ^ 2) = s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + x * s)) := by
  field
