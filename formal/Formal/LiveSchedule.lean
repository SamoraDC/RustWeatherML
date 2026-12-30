import Mathlib.Tactic

/-! Forecast eligibility with imperfect issue coverage. The finite population
is determined by observations and a separately recorded comparator. All
elements are distinct keys including issue, station, validity and variable.
This does not assume that reports themselves are missing at random. -/
namespace LiveSchedule
open Finset
variable {I : Type*} [DecidableEq I]

def paired (ref pred : Finset I) := ref ∩ pred

noncomputable def avg (s : Finset I) (loss : I → ℝ) : ℝ :=
  (∑ i ∈ s, loss i) / s.card

theorem subset (ref pred : Finset I) : paired ref pred ⊆ ref :=
  inter_subset_left

/-- Cardinality equality is sufficient here precisely because pairing
first established containment, and the keys are unique. -/
theorem complete (ref pred : Finset I) :
    ref.card - (paired ref pred).card = 0 ↔ paired ref pred = ref := by
  constructor
  · intro h
    exact eq_of_subset_of_card_le (subset ref pred) (Nat.sub_eq_zero_iff_le.mp h)
  · intro h
    rw [h, Nat.sub_self]

theorem represents (ref pred : Finset I) :
    ref.card - (paired ref pred).card = 0 ↔
      ∀ loss : I → ℝ, avg (paired ref pred) loss = avg ref loss := by
  rw [complete]
  constructor
  · intro h f
    rw [h]
  · intro all
    apply eq_of_subset_of_card_le (subset ref pred)
    by_contra! gap
    have missing : ¬ ref ⊆ paired ref pred :=
      fun h => (not_le.mpr gap) (card_le_card h)
    obtain ⟨i, hi, ho⟩ := not_subset.mp missing
    have h := all (fun j => if i = j then 1 else 0)
    have hpos : (0:ℝ) < ref.card := by
      exact_mod_cast card_pos.mpr ⟨i,hi⟩
    simp [avg, hi, ho] at h
    exact hpos.ne h

/-- Given a fixed denominator, a bounded loss on omitted rows limits the
total unmeasured loss. Brier loss has bound 1. Absolute error needs an
additional hypothesis. -/
theorem omitted (ref pred : Finset I) (loss : I → ℝ) (B : ℝ)
    (bounded : ∀ i ∈ ref \ paired ref pred, 0 ≤ loss i ∧ loss i ≤ B) :
    let delta := (∑ i ∈ ref, loss i) - ∑ i ∈ paired ref pred, loss i
    0 ≤ delta ∧ delta ≤ ((ref.card - (paired ref pred).card : ℕ) : ℝ) * B := by
  let s := paired ref pred
  have hs : s ⊆ ref := subset ref pred
  have decomp : (∑ i ∈ ref, loss i) - ∑ i ∈ s, loss i = ∑ i ∈ ref \ s, loss i := by
    have t := sum_sdiff hs (f := loss)
    linarith
  change 0 ≤ (∑ i ∈ ref, loss i) - ∑ i ∈ s, loss i ∧
    (∑ i ∈ ref, loss i) - ∑ i ∈ s, loss i ≤ ((ref.card - s.card : ℕ) : ℝ) * B
  rw [decomp]
  constructor
  · exact sum_nonneg fun i h => (bounded i h).1
  · calc
      _ ≤ ∑ _i ∈ ref \ s, B := sum_le_sum fun i h => (bounded i h).2
      _ = _ := by rw [sum_const, nsmul_eq_mul, card_sdiff_of_subset hs]

theorem brier {p y : ℝ} (hp : p ∈ Set.Icc (0:ℝ) 1) (hy : y = 0 ∨ y = 1) :
    0 ≤ (p-y)^2 ∧ (p-y)^2 ≤ 1 := by
  rcases hp with ⟨a,b⟩
  rcases hy with rfl|rfl <;> constructor <;> nlinarith [sq_nonneg p, sq_nonneg (p-1)]

theorem selective :
    avg ({false,true} : Finset Bool) (fun hard => if hard then 6 else 1) > 2 ∧
    avg ({false} : Finset Bool) (fun hard => if hard then 6 else 1) < 2 := by
  norm_num [avg]

end LiveSchedule
