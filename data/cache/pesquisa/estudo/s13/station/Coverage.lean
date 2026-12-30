import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# An interval rule that controls the long-run share of misses

**Not in use.** The ranges published today are fixed quantiles (10 % and 90 %) of past errors, and no program of the
project runs the rule below. The theorems describe a possible replacement.

The interval is `forecast ± q t * scale`. After each outcome the size `q` grows a little on a miss and shrinks a little
on a hit. The scores `|observed - forecast| / scale` may be any sequence between 0 and a bound `B` known in advance.
The share of misses then tends to the promised `α` at rate `1 / T`.

What the theorems do not say:
* that the intervals are narrow, or that they are right for each city, hour or kind of weather. Only the share of misses
  over all rounds is controlled (`Limits.all_misses_on_hard_rounds`);
* anything about missing outcomes, delays that vary, or a size cut at zero by the program;
* much after a short time. With `B = 18.5` (the largest standardised error in the saved forecasts), `η = 0.05` and one
  forecast a day, the margin of `coverage` after a year is 1.02: larger than any share, so it says nothing.
-/

namespace Coverage

/-- 1 when the observation fell outside the interval. -/
noncomputable def miss (q s : ℝ) : ℝ := if q < s then 1 else 0

/-- Online interval size. `delay` = number of rounds before an outcome becomes known. -/
noncomputable def size (η α q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ) : ℕ → ℝ
  | 0 => q₀
  | t + 1 => size η α q₀ delay score t +
      (if delay ≤ t then η * (miss (size η α q₀ delay score (t - delay)) (score (t - delay)) - α) else 0)
termination_by t => t

/-- One round of the recursion, as an equation. -/
lemma size_succ (η α q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ) (t : ℕ) :
    size η α q₀ delay score (t + 1) = size η α q₀ delay score t +
      (if delay ≤ t then η * (miss (size η α q₀ delay score (t - delay)) (score (t - delay)) - α) else 0) := by
  rw [size]

/-- In `k` rounds the size falls by at most `k η α` and rises by at most `k η (1 - α)`. -/
lemma size_drift {η α : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ)
    (t k : ℕ) :
    size η α q₀ delay score t - k * (η * α) ≤ size η α q₀ delay score (t + k) ∧
      size η α q₀ delay score (t + k) ≤ size η α q₀ delay score t + k * (η * (1 - α)) := by
  have hfall : 0 < η * α := mul_pos hη hα
  have hrise : 0 < η * (1 - α) := mul_pos hη (sub_pos.2 hα1)
  induction k with
  | zero => simp
  | succ k ih =>
    obtain ⟨hlo, hhi⟩ := ih
    rw [← add_assoc, size_succ]
    push_cast
    unfold miss
    split_ifs <;> constructor <;> linarith

/-- With a delay the size leaves `[0, B]` by at most `delay + 1` updates: the one that crosses and those pending. -/
lemma size_mem_delayed {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (delay t : ℕ) :
    -((delay + 1) * (η * α)) ≤ size η α q₀ delay score t ∧
      size η α q₀ delay score t ≤ B + (delay + 1) * (η * (1 - α)) := by
  have hfall : 0 < η * α := mul_pos hη hα
  have hrise : 0 < η * (1 - α) := mul_pos hη (sub_pos.2 hα1)
  induction t with
  | zero =>
    rw [size]
    exact ⟨by linarith [mul_pos delay.cast_add_one_pos hfall], by linarith [mul_pos delay.cast_add_one_pos hrise]⟩
  | succ t ih =>
    by_cases h : delay ≤ t
    · -- The outcome that arrives now is the one of round `r`, `delay + 1` rounds before the new size.
      obtain ⟨hlo, hhi⟩ := ih
      obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le' h
      have hstep := size_succ η α q₀ delay score (r + delay)
      have hdrift := size_drift hη hα hα1 q₀ delay score r (delay + 1)
      rw [ite_eq_left h, Nat.add_sub_cancel] at hstep
      rw [← add_assoc] at hdrift
      push_cast at hdrift
      unfold miss at hstep
      split_ifs at hstep with hmiss
      · -- A miss: the size rises, but it was below `score r ≤ B` at round `r`.
        exact ⟨by linarith, by linarith [hs r]⟩
      · -- A hit: the size falls, but it was at least `score r ≥ 0` at round `r`.
        exact ⟨by linarith [hs r], by linarith⟩
    · -- Nothing is known yet: the size does not move.
      rwa [size_succ, ite_eq_right h, add_zero]

/-- Without delay the size stays in a fixed band.
Does not say: that the band is narrow. It is wider than `B`. -/
theorem size_mem {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (t : ℕ) :
    -(η * α) ≤ size η α q₀ 0 score t ∧ size η α q₀ 0 score t ≤ B + η * (1 - α) := by
  simpa using size_mem_delayed hη hα hα1 hq hs 0 t

/-- Telescoping: the size is its start plus `η` times the sum of `miss - α` over the outcomes already known. -/
lemma size_eq_sum (η α q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ) (t : ℕ) :
    size η α q₀ delay score t =
      q₀ + η * ∑ i ∈ Finset.range (t - delay), (miss (size η α q₀ delay score i) (score i) - α) := by
  induction t with
  | zero => simp [size]
  | succ t ih =>
    rw [size_succ, ih]
    split_ifs with h
    · rw [Nat.succ_sub h, Finset.sum_range_succ]
      ring
    · rw [Nat.sub_eq_zero_of_le (by omega : t ≤ delay), Nat.sub_eq_zero_of_le (by omega : t + 1 ≤ delay)]
      simp

/-- Exact error of the miss rate, read from the size at round `T + delay`, when the first `T` outcomes are known. -/
lemma missRate_sub_eq {η : ℝ} (hη : 0 < η) (α q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ) {T : ℕ} (hT : 0 < T) :
    (∑ t ∈ Finset.range T, miss (size η α q₀ delay score t) (score t)) / T - α =
      (size η α q₀ delay score (T + delay) - q₀) / (η * T) := by
  have hT' : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hT.ne'
  rw [size_eq_sum η α q₀ delay score (T + delay), Nat.add_sub_cancel, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_range, nsmul_eq_mul]
  field_simp
  ring

/-- If the size at round `T + delay` is within `c` of its start, the miss rate is within `c / (η T)` of `α`. -/
lemma abs_missRate_sub_le {η α q₀ c : ℝ} (hη : 0 < η) {delay : ℕ} {score : ℕ → ℝ} {T : ℕ} (hT : 0 < T)
    (h : |size η α q₀ delay score (T + delay) - q₀| ≤ c) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ delay score t) (score t)) / T - α| ≤ c / (η * T) := by
  have hηT : 0 < η * T := mul_pos hη (Nat.cast_pos.2 hT)
  rw [missRate_sub_eq hη α q₀ delay score hT, abs_div, abs_of_pos hηT]
  exact div_le_div_of_nonneg_right h hηT.le

/-- **Long-run share of misses.** After `T` rounds it differs from the promised `α` by at most `(B + η) / (η T)`, for
every sequence of scores in `[0, B]`, even if the climate or the models change. It needs `B` in advance, a fixed step
`η`, and every outcome before the next round.
Does not say: that the promise holds for each kind of case, or that the margin is small. -/
theorem coverage {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) {T : ℕ} (hT : 0 < T) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ 0 score t) (score t)) / T - α| ≤ (B + η) / (η * T) := by
  have hfall : 0 < η * α := mul_pos hη hα
  have hrise : 0 < η * (1 - α) := mul_pos hη (sub_pos.2 hα1)
  obtain ⟨hlo, hhi⟩ := size_mem hη hα hα1 hq hs T
  have hmove : |size η α q₀ 0 score T - q₀| ≤ B + η := abs_le.2 ⟨by linarith, by linarith⟩
  exact abs_missRate_sub_le (delay := 0) hη hT hmove

/-- The same promise, with a slightly larger margin, when every outcome becomes known exactly `delay` rounds later.
Does not say: anything about outcomes that never arrive, or whose delay varies. -/
theorem coverage_delayed {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (delay : ℕ) {T : ℕ} (hT : 0 < T) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ delay score t) (score t)) / T - α| ≤
      (B + (delay + 1) * η) / (η * T) := by
  have hfall : 0 < (delay + 1) * (η * α) := mul_pos delay.cast_add_one_pos (mul_pos hη hα)
  have hrise : 0 < (delay + 1) * (η * (1 - α)) := mul_pos delay.cast_add_one_pos (mul_pos hη (sub_pos.2 hα1))
  obtain ⟨hlo, hhi⟩ := size_mem_delayed hη hα hα1 hq hs delay (T + delay)
  have hmove : |size η α q₀ delay score (T + delay) - q₀| ≤ B + (delay + 1) * η :=
    abs_le.2 ⟨by linarith, by linarith⟩
  exact abs_missRate_sub_le hη hT hmove

end Coverage
