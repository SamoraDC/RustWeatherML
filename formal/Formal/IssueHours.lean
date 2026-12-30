import Formal.LiveSchedule

/-! An external schedule for a three-hourly UTC forecast.

`first` is the left edge of a window of 3 * n complete UTC hours. Each
archive contributes at most once by its integer issue hour. These results
say nothing about the authenticity of a recorded time or about the reason for
an absence. The last result treats a nonnegative loss without a known cap.
-/

namespace IssueHours
open Finset

def slots (first : ℤ) (n : ℕ) : Finset ℤ :=
  (range n).image fun (k : ℕ) => first + (-first) % 3 + 3 * (k : ℤ)

theorem mem_slots (first t : ℤ) (n : ℕ) :
    t ∈ slots first n ↔ first ≤ t ∧ t < first + 3 * (n : ℤ) ∧ t % 3 = 0 := by
  simp only [slots, mem_image, mem_range]
  constructor
  · rintro ⟨k, hk, he⟩
    omega
  · rintro ⟨h₁,h₂,h₃⟩
    refine ⟨((t - first) / 3).toNat, ?_, ?_⟩ <;> omega

theorem size (first : ℤ) (n : ℕ) : (slots first n).card = n := by
  unfold slots
  rw [card_image_of_injective, card_range]
  intro a b h
  dsimp only at h
  omega

theorem thirty_days (endHour : ℤ) :
    (slots (endHour - 720) 240).card = 240 ∧
    ∀ t, t ∈ slots (endHour - 720) 240 ↔
      endHour - 720 ≤ t ∧ t < endHour ∧ t % 3 = 0 := by
  refine ⟨size _ _, ?_⟩
  intro t
  rw [mem_slots]
  omega

/-- Adding only records outside the plan cannot repair a gap. -/
theorem off_cycle (plan present extra : Finset ℤ)
    (disjoint : ∀ t ∈ plan, t ∉ extra) :
    plan \ (present ∪ extra) = plan \ present := by
  ext t
  simp only [mem_sdiff, mem_union]
  by_cases h : t ∈ plan
  · simp [h, disjoint t h]
  · simp [h]

theorem accounting (plan present : Finset ℤ) :
    (plan \ present).card + (plan ∩ present).card = plan.card :=
  card_sdiff_add_card_inter _ _

/-- A changed time preserves file count yet loses a valid issue. -/
theorem replaced :
    (slots 0 2).card = ({1,3} : Finset ℤ).card ∧
    slots 0 2 \ ({1,3} : Finset ℤ) = {0} := by decide

/-- Observing the losses on every present key still cannot give a finite
upper bound on the average absolute error over an incomplete schedule, under
the sole assumption of nonnegativity. -/
theorem hidden_loss {I : Type*} [DecidableEq I]
    (plan present : Finset I) (loss : I → ℝ) (h : ∀ i ∈ plan ∩ present, 0 ≤ loss i)
    (gap : (plan \ present).Nonempty) (t : ℝ) :
    ∃ l : I → ℝ, (∀ i ∈ plan, 0 ≤ l i) ∧ (∀ i ∈ plan ∩ present, l i = loss i) ∧
      t < LiveSchedule.avg plan l := by
  obtain ⟨j, hj⟩ := gap
  obtain ⟨hjp, hjm⟩ := mem_sdiff.mp hj
  let l := fun i => if i ∈ plan ∩ present then loss i else max 0 (t * plan.card) + 1
  have hn : ∀ i ∈ plan, 0 ≤ l i := by
    intro i _
    dsimp [l]
    split
    · exact h i (by assumption)
    · positivity
  refine ⟨l, hn, fun i hi => ite_eq_left hi, ?_⟩
  have hp : (0 : ℝ) < plan.card := by exact_mod_cast card_pos.mpr ⟨j, hjp⟩
  have big : t * plan.card < l j := by
    simp only [l, mem_inter, hjm, and_false, ite_false]
    linarith [le_max_right (0 : ℝ) (t * plan.card)]
  exact (lt_div_iff₀ hp).mpr (lt_of_lt_of_le big (single_le_sum hn hjp))

end IssueHours
