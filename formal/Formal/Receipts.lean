import Mathlib.Tactic

/-! # A completed acquisition is the information cutoff

The clock is UTC in nanoseconds. A request can fail. Even then the decision to
omit it cannot be used before its completion. This file does not authenticate
a provider's publication time, a client clock, or a local digest.
-/
namespace Receipts

structure Attempt where
  requested : ℤ
  completed : ℤ
  success : Bool

def ordered (start cutoff : ℤ) (event : Attempt) : Prop :=
  start ≤ event.requested ∧ event.requested ≤ event.completed ∧ event.completed ≤ cutoff

def hour (time : ℤ) : ℤ := time / 3600000000000

def closed (start cutoff replay : ℤ) (events : List Attempt) : Prop :=
  0 < start ∧ start ≤ cutoff ∧ cutoff ≤ replay ∧ hour start = hour cutoff ∧
    ∀ e ∈ events, ordered start cutoff e

variable {start cutoff replay : ℤ} {events : List Attempt} {e : Attempt}

/-- Both the original decoder's choice of hour and the final hour agree
with the hour of *every* receipt, including optional failures. -/
theorem one_hour (ok : closed start cutoff replay events) (mem : e ∈ events) :
    hour start = hour e.requested ∧ hour e.requested = hour e.completed ∧
    hour e.completed = hour cutoff ∧ e.completed ≤ replay := by
  obtain ⟨_, _, ready, same, each⟩ := ok
  obtain ⟨a,b,c⟩ := each e mem
  unfold hour at *
  omega

/-- Replaying earlier would condition on future information. -/
theorem too_early (bad : replay < cutoff) : ¬ closed start cutoff replay events := by
  intro w
  exact bad.not_ge w.2.2.1

theorem late_failure (mem : e ∈ events) (bad : cutoff < e.completed) :
    ¬ closed start cutoff replay events := by
  intro w
  exact bad.not_ge (w.2.2.2.2 e mem).2.2

/-- Delaying the replay may turn an unready record into a ready one. It can
never fix an event captured after the declared cutoff. -/
theorem later {r : ℤ} (ok : closed start cutoff replay events) (h : replay ≤ r) :
    closed start cutoff r events := by
  obtain ⟨a,b,c,d,e⟩ := ok
  exact ⟨a,b,c.trans h,d,e⟩

/-- A sub-hour timestamp can still be too late for a forecast that claims
an exact whole-hour cutoff. This is why the end of retrieval is recorded. -/
theorem same_hour_is_not_early (h : ℤ) :
    hour (3600000000000*h) = hour (3600000000000*h + 1) ∧
      3600000000000*h < 3600000000000*h + 1 := by
  unfold hour
  omega

/-- Even a perfectly recorded receipt is insufficient to reconstruct when
the provider first published the response. -/
theorem published_not_identified (origin receipt : ℤ) (h : origin < receipt) :
    ∃ a b : ℤ, origin ≤ a ∧ a ≤ receipt ∧ origin ≤ b ∧ b ≤ receipt ∧ a ≠ b :=
  ⟨origin,receipt,le_rfl,h.le,h.le,le_rfl,h.ne⟩

/-- The first whole-hour target following the acquisition belongs to the
future, even if the receipt came in the last nanosecond of the issue hour. -/
theorem target_future (ok : closed start cutoff replay events)
    (lead : ℤ) (positive : 1 ≤ lead) :
    cutoff < 3600000000000 * (hour start + lead) := by
  rw [ok.2.2.2.1]
  unfold hour
  omega

end Receipts
