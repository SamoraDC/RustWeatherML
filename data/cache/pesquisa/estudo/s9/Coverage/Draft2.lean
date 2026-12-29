import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Prediction intervals that keep their promise in any climate

The interval is `forecast ± q t * scale`. After each outcome the size `q` grows a little on a miss and shrinks a
little on a hit. No assumption is made about the weather: `score` is an arbitrary sequence in `[0, B]`
(`score t = |observed - forecast| / scale`). The share of misses converges to the promised `α` at rate `1/T`.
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

/-- In `k` rounds the size drops by at most `k η α` and grows by at most `k η (1 - α)`. -/
lemma size_drift {η α : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (q₀ : ℝ) (delay : ℕ) (score : ℕ → ℝ) (t k : ℕ) :
    size η α q₀ delay score t - k * (η * α) ≤ size η α q₀ delay score (t + k) ∧
      size η α q₀ delay score (t + k) ≤ size η α q₀ delay score t + k * (η * (1 - α)) := by
  have hdrop : 0 < η * α := mul_pos hη hα
  have hgrow : 0 < η * (1 - α) := mul_pos hη (sub_pos.2 hα1)
  induction k with
  | zero => simp
  | succ k ih =>
    obtain ⟨hlo, hhi⟩ := ih
    rw [← add_assoc, size_succ]
    push_cast
    unfold miss
    split_ifs <;> constructor <;> linarith

/-- The band for any delay. The outcome of round `r` pushes the size up only if `size r < B` and down only if
`0 ≤ size r`, and it arrives `delay + 1` rounds later, so the size overshoots by at most `delay + 1` updates. -/
lemma size_mem_delayed {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (delay t : ℕ) :
    -((delay + 1) * (η * α)) ≤ size η α q₀ delay score t ∧
      size η α q₀ delay score t ≤ B + (delay + 1) * (η * (1 - α)) := by
  have hdrop : 0 < η * α := mul_pos hη hα
  have hgrow : 0 < η * (1 - α) := mul_pos hη (sub_pos.2 hα1)
  induction t with
  | zero =>
    rw [size]
    exact ⟨by linarith [mul_pos delay.cast_add_one_pos hdrop, hq.1],
      by linarith [mul_pos delay.cast_add_one_pos hgrow, hq.2]⟩
  | succ t ih =>
    by_cases h : delay ≤ t
    · obtain ⟨hlo, hhi⟩ := ih
      obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le' h
      have hstep := size_succ η α q₀ delay score (r + delay)
      have hdrift := size_drift hη hα hα1 q₀ delay score r (delay + 1)
      rw [ite_eq_left h, Nat.add_sub_cancel] at hstep
      rw [← add_assoc] at hdrift
      push_cast at hdrift
      unfold miss at hstep
      split_ifs at hstep with hmiss
      · exact ⟨by linarith, by linarith [hs r]⟩
      · exact ⟨by linarith [hs r], by linarith⟩
    · rwa [size_succ, ite_eq_right h, add_zero]

/-- Without delay the size stays in a fixed band. -/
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

/-- The first `T` outcomes are all known at round `T + delay`: if by then the size is within `c` of its start, the
miss rate over those `T` rounds is within `c / (η T)` of `α`. -/
lemma missRate_error_le {η α q₀ c : ℝ} (hη : 0 < η) {delay : ℕ} {score : ℕ → ℝ} {T : ℕ} (hT : 0 < T)
    (h : |size η α q₀ delay score (T + delay) - q₀| ≤ c) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ delay score t) (score t)) / T - α| ≤ c / (η * T) := by
  have hT' : (0 : ℝ) < T := Nat.cast_pos.2 hT
  rw [size_eq_sum, Nat.add_sub_cancel, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range,
    nsmul_eq_mul, add_sub_cancel_left, abs_mul, abs_of_pos hη] at h
  rw [div_sub' hT'.ne', abs_div, abs_of_pos hT', div_le_div_iff₀ hT' (mul_pos hη hT')]
  nlinarith

/-- **Coverage without assumptions.** After `T` rounds the observed miss rate differs from the promised `α` by at
most `(B + η) / (η T)`, for every sequence of outcomes, even if the climate or the models change. -/
theorem coverage {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) {T : ℕ} (hT : 0 < T) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ 0 score t) (score t)) / T - α| ≤ (B + η) / (η * T) := by
  have hdrop : 0 < η * α := mul_pos hη hα
  have hgrow : 0 < η * (1 - α) := mul_pos hη (sub_pos.2 hα1)
  obtain ⟨hlo, hhi⟩ := size_mem hη hα hα1 hq hs (T + 0)
  exact missRate_error_le hη hT (abs_le.2 ⟨by linarith, by linarith⟩)

/-- The same promise when each outcome becomes known only `delay` rounds later, as in production. -/
theorem coverage_delayed {η α q₀ B : ℝ} (hη : 0 < η) (hα : 0 < α) (hα1 : α < 1) (hq : 0 ≤ q₀ ∧ q₀ ≤ B)
    {score : ℕ → ℝ} (hs : ∀ t, 0 ≤ score t ∧ score t ≤ B) (delay : ℕ) {T : ℕ} (hT : 0 < T) :
    |(∑ t ∈ Finset.range T, miss (size η α q₀ delay score t) (score t)) / T - α| ≤
      (B + (delay + 1) * η) / (η * T) := by
  have hdrop := mul_pos (delay.cast_add_one_pos (α := ℝ)) (mul_pos hη hα)
  have hgrow := mul_pos (delay.cast_add_one_pos (α := ℝ)) (mul_pos hη (sub_pos.2 hα1))
  obtain ⟨hlo, hhi⟩ := size_mem_delayed hη hα hα1 hq hs delay (T + delay)
  exact missRate_error_le hη hT (abs_le.2 ⟨by linarith, by linarith⟩)

end Coverage

#print axioms Coverage.size_mem
#print axioms Coverage.coverage
#print axioms Coverage.coverage_delayed
