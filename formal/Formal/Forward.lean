import Formal.Availability

/-! Cross-fitting with a one-sided embargo. Clock in UTC hours. These lemmas
describe admissibility; they do not establish any release time at the provider. -/
namespace Forward

/-- A two-sided purge can omit the entire target interval and still leak. -/
theorem future_block (a b : ℤ) (order : a < b) :
    ∃ t, (t < a-168 ∨ b+744 ≤ t) ∧ t ∉ Set.Ico a b ∧ a < t := by
  refine ⟨b+744, Or.inr le_rfl, ?_, by omega⟩
  simp only [Set.mem_Ico]
  omega

/-- A valid hour may be in the *next* block within a 25-hour window.
Even its later calibration must have been fitted before the common issue. -/
theorem whole_day {start valid block report issue : ℤ}
    (member : start ≤ valid ∧ valid ≤ start+24)
    (history : report < block-168) (belongs : block ≤ valid)
    (horizon : start-72 ≤ issue) :
    report + 24 < issue := by omega

/-- A path covers the hours midnight to midnight-1, never a partial day. -/
theorem path {midnight boundary block issue : ℤ}
    (finished : midnight+24 ≤ block-168)
    (first : boundary-24 ≤ block ∧ block ≤ boundary+24)
    (timely : boundary-72 ≤ issue) :
    midnight+23+24 < issue := by omega

/-- A fitted rule sees only received data in a fixed calendar prefix. -/
def eligible (cut : ℤ) (s : Availability.Stamp) : Bool :=
  Availability.reports (cut-168) s

theorem filter_stable {cut : ℤ} {α : Type}
    (fit : List Availability.Stamp → α) (past hidden : List Availability.Stamp)
    (late : ∀ s ∈ hidden, cut-168 ≤ s.valid ∨ cut-168 ≤ s.received) :
    fit ((past ++ hidden).filter (eligible cut)) = fit (past.filter (eligible cut)) := by
  rw [List.filter_append]
  have empty : hidden.filter (eligible cut) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro s hs
    have h := late s hs
    simp [eligible,Availability.reports]
    omega
  rw [empty,List.append_nil]

/-- A rule learnt before the change of regime is independent of later writes
to another copy of the model. -/
def kept {α : Type} (cut : ℤ) (archive current : ℤ → α) (t : ℤ) :=
  if t < cut then archive t else current t

theorem no_rewrite {α : Type} (archive old new : ℤ → α) {cut t : ℤ} (before : t < cut) :
    kept cut archive old t = kept cut archive new t ∧ kept cut archive new t = archive t := by
  simp [kept,before]

theorem fresh {α : Type} (archive current : ℤ → α) {cut t : ℤ} (now : cut ≤ t) :
    kept cut archive current t = current t := by
  simp [kept,not_lt.mpr now]

/-- The current-hour case (equality) is distinct from a future forecast. -/
theorem correction_time {valid last delay : ℤ} :
    (∃ issued, last+delay ≤ issued ∧ issued < valid) ↔ delay < valid-last := by
  constructor
  · rintro ⟨issued,h,j⟩
    omega
  · intro h
    exact ⟨valid-1,by omega,by omega⟩
end Forward
