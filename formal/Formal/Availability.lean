import Mathlib.Data.Int.Basic
import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-! # Separation between observation, data release, arrival and the first excluded hour
The theorem about future editions applies to any downstream algorithm that depends only
on the eligible list. It cannot prove that an external service recorded the correct instant.
-/

namespace Availability

structure Stamp where
  origin : ℤ
  released : ℤ
  received : ℤ
  valid : ℤ
  ordered : origin ≤ released ∧ released ≤ received

def entered (issue : ℤ) (s : Stamp) : Bool := decide (s.received ≤ issue)

def reports (stop : ℤ) (s : Stamp) : Bool :=
  decide (s.valid < stop ∧ s.received < stop)

theorem no_lookahead {s : Stamp} {t : ℤ} (h : entered t s = true) :
    s.origin ≤ t ∧ s.released ≤ t := by
  have h1 := s.ordered
  simp [entered] at h
  omega

theorem exclusive {s : Stamp} {stop : ℤ} (h : reports stop s = true) :
    s.valid < stop ∧ s.received < stop ∧ s.origin < stop := by
  have h1 := s.ordered
  simp [reports] at h
  omega

theorem never_first {s : Stamp} {stop : ℤ} (h : s.valid = stop ∨ s.received = stop) :
    reports stop s = false := by
  simp [reports]
  omega

theorem future_editions {α : Type} (f : List Stamp → α) (t : ℤ)
    (earlier later : List Stamp) (h : ∀ s ∈ later, t < s.received) :
    f ((earlier ++ later).filter (entered t)) = f (earlier.filter (entered t)) := by
  have empty : later.filter (entered t) = [] := by
    induction later with
    | nil => rfl
    | cons x xs ih =>
        have a := h x (by simp)
        have b := ih (fun s hs => h s (by simp [hs]))
        simp [entered, a.not_ge] at b ⊢
        exact b
  simp [List.filter_append,empty]

/-- An arrival even one second past the hour is unavailable until the next whole hour.
The second formula covers negative epochs as well. -/
def firstHour (t : ℤ) : ℤ := t / 3600 + if t % 3600 = 0 then 0 else 1

theorem round_up (t h : ℤ) : firstHour t ≤ h ↔ t ≤ 3600 * h := by
  unfold firstHour
  split <;> omega

/-- A D1 target at t−48 and a D2 target at t−24 have the same nominal
cutoff as D3 at t. A later release still needs to pass the separate test. -/
theorem diagonal (t d k : ℤ) :
    (t - 24*(d-k)) - 24*k = t - 24*d := by ring

theorem next_older (t d : ℤ) : t - 24*(d+1) ≤ t - 24*d := by omega

/-- For a memory restricted to the same hour of earlier days, even one hour of
delivery lag rules out the same clock time on the nominal day of issuance. -/
theorem aligned_delay (t lead lag age : ℤ) (h : 1 ≤ lag ∧ lag ≤ 24) :
    t - 24*age + lag ≤ t-24*lead ↔ lead + 1 ≤ age := by omega

theorem causal_filter {A B : Type} (step : B → A → B) (initial : B) (past : List A)
    (x y : List A) :
    ((past ++ x).take past.length).foldl step initial =
    ((past ++ y).take past.length).foldl step initial := by simp

end Availability
