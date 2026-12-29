import Formal.Vintage
/-! A nominal bulletin for the next two local dates. The initial, precomputed
day-ahead baseline must itself be independent of unreceived observations.
No forecast skill or actual provider receipt time is assumed. -/
namespace AlertClock
open Vintage

def column (offset : ℤ) := (offset+23)/24

/-- Earliest band number whose issuance is not later than the bulletin. -/
theorem column_ok (tomorrow offset k : ℤ) :
    bandIssue (tomorrow+offset) k ≤ tomorrow-1 ↔ column offset ≤ k := by
  unfold bandIssue column
  omega

theorem calendar :
    (column 0, column 23, column 24, column 25) = (0,1,1,2) := by decide

theorem late (tomorrow : ℤ) :
    bandIssue (tomorrow+25) 1 = tomorrow-1+1 := by
  unfold bandIssue
  omega

/-- Check the guidance of every hour, including a longer target date.
An index beyond the three archived columns is a missing forecast. -/
theorem whole_window (tomorrow offset h : ℤ) :
    eligible (tomorrow-1) (tomorrow+offset+h) 0 (column offset+h/24) := by
  unfold eligible column
  omega

theorem rain (tomorrow delay i : ℤ) :
    i < tomorrow-delay ↔ i+delay ≤ tomorrow-1 := by omega

theorem premature {delay : ℤ} (tomorrow : ℤ) (hd : 0 < delay) :
    tomorrow-1 < tomorrow-1+delay := by omega

/-- Replacing the complete current day with truth is in general observable
when the final reading would have changed that day's maximum. -/
theorem false_alarm :
    ((30:ℤ) - 25 ≥ 4) ∧ ¬ ((28:ℤ) - 25 ≥ 4) := by decide

theorem bulletin_fixed {α β γ : Type} {first lag : ℤ}
    (emit : α → (Fin 24 → β) → γ) (forecasts : α) (a b : ℤ → β)
    (same : ∀ i, i+lag ≤ first-1 → a i = b i) :
    emit forecasts (fun i => a (first-lag-24+(i.val:ℤ))) =
      emit forecasts (fun i => b (first-lag-24+(i.val:ℤ))) := by
  congr 1
  funext i
  exact same _ (by omega)
end AlertClock
