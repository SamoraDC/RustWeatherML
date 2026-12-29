import Mathlib.Tactic

/-! # Nominal archive horizons are not provider receipts

Ages are zero-based, so column a denotes "previous day (a+1)" for
one valid time. A uniform nonnegative delay is an explicit scenario.
Every claim is about this timing model, not publication by an API.
-/
namespace Vintage

def eligible (issue valid lag a : ℤ) : Prop :=
  valid - 24*(a+1) + lag ≤ issue

def age (issue valid lag : ℤ) : ℤ := (valid-issue+lag-1)/24

theorem first_eligible (issue valid lag a : ℤ) :
    eligible issue valid lag a ↔ age issue valid lag ≤ a := by
  unfold eligible age
  omega

theorem future {issue valid lag : ℤ} (h : issue < valid) (m : 0 ≤ lag) :
    0 ≤ age issue valid lag := by unfold age;omega

theorem available {issue valid lag : ℤ} (h : issue < valid) (m : 0 ≤ lag) :
    (∃ a : ℤ, 0 ≤ a ∧ a < 3 ∧ eligible issue valid lag a) ↔ valid+lag ≤ issue+72 := by
  constructor
  · rintro ⟨a,lo,hi,w⟩
    unfold eligible at w
    omega
  · intro k
    exact ⟨age issue valid lag, future h m, by unfold age;omega, (first_eligible ..).mpr le_rfl⟩

/-- Distinct anchors: D1 for the next 24 hours and D1 at least 24
hours before the *first* target can name different columns. -/
def bandIssue (first k : ℤ) : ℤ := first - 1 - 24*k

theorem band_first (first k offset : ℤ) :
    age (bandIssue first k) (first+offset) 0 = k + offset/24 := by
  unfold age bandIssue
  omega

theorem context (first k offset : ℤ) (earlier : offset ≤ 0) :
    eligible (bandIssue first k) (first+offset) 0 k := by
  unfold eligible bandIssue
  omega

theorem same_age (first k offset : ℤ) :
    eligible (bandIssue first k) (first+offset) 0 k ↔ offset < 24 := by
  unfold eligible bandIssue
  omega

theorem strict_first (first k offset : ℤ) (h : 0 ≤ offset) :
    eligible (first-24*(k+1)) (first+offset) 0 k ↔ offset=0 := by
  unfold eligible
  omega

theorem start_72 (first t : ℤ) (h : first < t) (a : ℤ) (ha : a < 3) :
    ¬eligible (first-72) t 0 a := by
  unfold eligible
  omega

theorem local_25 (first : ℤ) :
    age (bandIssue first 0) (first+24) 0 = 1 ∧
    age (bandIssue first 1) (first+24) 0 = 2 ∧
    age (bandIssue first 2) (first+24) 0 = 3 := by
  simp only [band_first]
  decide

/-- An echo at gap g comes from the report at first − 1 − g. -/
theorem near_report (first k g lag : ℤ) :
    first - 1 - g + lag ≤ bandIssue first k ↔ 24*k + lag ≤ g := by
  unfold bandIssue
  omega

/-- If future values differ, masking must take place *before* a
downstream transformation which could otherwise retain a trace of them. -/
theorem replace_late {I V W : Type*} (allowed : I → Bool)
    (x y : I → V) (same : ∀ i, allowed i = true → x i = y i)
    (compute : (I → Option V) → W) :
    compute (fun i => if allowed i then some (x i) else none) =
    compute (fun i => if allowed i then some (y i) else none) := by
  congr 1
  funext i
  cases h : allowed i with
  | false => simp
  | true => simp [same i h]

end Vintage
