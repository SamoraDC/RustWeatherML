import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Bounds before use of a near-surface persistence correction

The weather variable m is a proxy. Its role here is restricted to the interval [0,1].
No relation between m and nature is needed to bound a computed perturbation.
-/

namespace Mixing

noncomputable def step (m : ℝ) : ℝ := 3/5 + 7/20 * m

theorem possible {m : ℝ} (a : 0 ≤ m) (b : m ≤ 1) :
    3/5 ≤ step m ∧ step m ≤ 19/20 := by
  unfold step
  constructor <;> linarith

theorem product_bound {n : ℕ} (p m : ℝ)
    (hm : 0 ≤ m ∧ m ≤ 1) (hp : (3/5:ℝ)^n ≤ p ∧ p ≤ (19/20:ℝ)^n) :
    (3/5:ℝ)^(n+1) ≤ p * step m ∧ p * step m ≤ (19/20:ℝ)^(n+1) := by
  have h := possible hm.1 hm.2
  have a : (0:ℝ) ≤ 3/5 := by linarith
  have b : (0:ℝ) ≤ 19/20 := by linarith
  have hn := (pow_nonneg a n).trans hp.1
  rw [pow_succ, pow_succ]
  exact ⟨mul_le_mul hp.1 h.1 a hn, mul_le_mul hp.2 h.2 (a.trans h.1) (pow_nonneg b _)⟩

/-- Both the weather-dependent and reference products obey the same bounds.
This is an upper bound on shift magnitude before seeing a single label. -/
theorem shifts {a b p q e k : ℝ} (hp : a ≤ p ∧ p ≤ b) (hq : a ≤ q ∧ q ≤ b)
    (he : |e| ≤ 4) (hk : 0 ≤ k ∧ k ≤ 1) :
    |k * e * (p-q)| ≤ 4 * (b-a) := by
  have h : |p-q| ≤ b-a := by rw [abs_le]; constructor <;> linarith
  rw [abs_mul, abs_mul, abs_of_nonneg hk.1]
  have v : k * |e| ≤ 4 := by
    calc
      _ ≤ 1 * 4 := mul_le_mul hk.2 he (abs_nonneg e) (by linarith)
      _ = _ := one_mul _
  exact mul_le_mul v h (abs_nonneg _) (by linarith)

theorem contracts {p m : ℝ} (hm : 0 ≤ m ∧ m ≤ 1) :
    |p * step m| ≤ |p| * (19/20) := by
  obtain ⟨a,b⟩ := possible hm.1 hm.2
  rw [abs_mul, abs_of_nonneg (show 0 ≤ step m by linarith)]
  exact mul_le_mul_of_nonneg_left b (abs_nonneg p)

/-- An unrestricted multiplier can turn an attenuator into an amplifier. -/
theorem outside_domain : 1 < step 2 := by unfold step; linarith

/-- The history-free normal equations lose uniqueness at zero energy. -/
theorem no_information : ∃ a b : ℝ, a ≠ b ∧ (0:ℝ) * a = 0 ∧ (0:ℝ) * b = 0 := by
  exact ⟨0, 1, zero_ne_one, zero_mul _, zero_mul _⟩

end Mixing
