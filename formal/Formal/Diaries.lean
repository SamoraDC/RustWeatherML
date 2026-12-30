import Formal.Apprentice
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

/-! Training samples one in three hours. This file checks which whole-day
memory a slot is allowed to see, the relation of the two memory traversals
and the loss decomposition. No stochastic independence is required.
The clock assumes an integer lag and UTC-aligned days. -/

namespace Diaries
open MasterApprentice Finset
noncomputable section

def count (delay phase : ℕ) := (delay - (phase+1) + 2) / 3

theorem cut (delay phase j : ℕ) :
    j < count delay phase ↔ 3*j+phase+1 < delay := by
  unfold count
  omega

theorem capacity {delay : ℕ} (phase : ℕ) (h : delay ≤ 24) :
    count delay phase ≤ 8 := by
  unfold count
  omega

theorem slow : (count 24 0, count 24 1, count 24 2) = (8,8,7) := by decide
theorem fast (phase : ℕ) : count 1 phase = 0 := by unfold count; omega

def through (d lead h delay : ℤ) :=
  24*(d+1-(lead+2+if h+1 < delay then 1 else 0))-1

def issue (d lead h : ℤ) := 24*(d-lead-1)+h

/-- Latest completed UTC day for each nominal issue. Both delivery and
the transition to the next date must have occurred. At lag zero a report
at 23 UTC may already be present but its day is still open. -/
theorem latest (d lead : ℤ) {h delay : ℤ}
    (clock : 0 ≤ h ∧ h < 24) (lag : 0 ≤ delay ∧ delay ≤ 24) :
    through d lead h delay + max 1 delay ≤ issue d lead h ∧
    issue d lead h < through d lead h delay + 24 + max 1 delay := by
  unfold through issue
  rcases le_total delay 1 with e|e
  · rw [max_eq_left e]
    split <;> omega
  · rw [max_eq_right e]
    split <;> omega

theorem open_at_23 (d lead : ℤ) :
    issue d lead 23 = through d lead 23 0 + 24 := by
  unfold through issue
  split <;> omega

theorem too_early (d lead : ℤ) {h delay : ℤ}
    (late : h+1 < delay) :
    issue d lead h < 24*(d+1-(lead+2))-1 + delay := by
  unfold issue
  omega

/-- The update consumes the pre-memory residual. An extra day of delay
moves the entire learned history back one index for the same list of rows. -/
def state {p : ℕ} (γ : ℝ) (rows : List (List (Obs p))) (day delay : ℕ) :=
  Memory.run γ (rows.take (day+1-delay))

theorem shift {p : ℕ} (γ : ℝ) (rows : List (List (Obs p))) (d delay : ℕ) :
    state γ rows (d+1) (delay+1) = state γ rows d delay := by
  unfold state
  rw [show d+1+1-(delay+1)=d+1-delay by omega]

theorem suffix {p : ℕ} (γ : ℝ) (historical extra : List (List (Obs p)))
    (d delay : ℕ) (enough : d+1-delay ≤ historical.length) :
    state γ (historical++extra) d delay = state γ historical d delay := by
  unfold state
  rw [List.take_append_of_le_length enough]

/-- A past hour teaches a one-dimensional station. Its pre-memory
intercept x controls the next query through the residual y-x. The past
hour itself can have zero direct loss in this traversal. -/
def nextMean (w d q y base x : ℝ) : ℝ :=
  base + (q * (w*d) / (1+w*d^2)) * (y-x)

theorem indirect (w d q y base x : ℝ) :
    HasDerivAt (nextMean w d q y base) (-(q*(w*d)/(1+w*d^2))) x := by
  have h := (((hasDerivAt_id' x).const_sub y).const_mul (q*(w*d)/(1+w*d^2))).const_add base
  change HasDerivAt (fun u => base + (q*(w*d)/(1+w*d^2)) * (y-u)) _ x
  simpa only [mul_neg, mul_one] using h

theorem matters {w d q : ℝ} (hw : 0 < w) (hd : d ≠ 0) (hq : q ≠ 0) :
    -(q*(w*d)/(1+w*d^2)) ≠ 0 := by
  exact neg_ne_zero.mpr (div_ne_zero (mul_ne_zero hq (mul_ne_zero hw.ne' hd)) (by positivity))

variable {I : Type*}

def part (s : Finset I) (select : I → Bool) (loss : I → ℝ → ℝ) (x : ℝ) :=
  ∑ i ∈ s, if select i then loss i x else 0

def mixed (s : Finset I) (older : I → Bool) (a b : I → ℝ → ℝ) (x : ℝ) :=
  ∑ i ∈ s, if older i then a i x else b i x

theorem split_loss (s : Finset I) (older : I → Bool) (a b : I → ℝ → ℝ) :
    mixed s older a b = part s older a + part s (fun i => !(older i)) b := by
  funext x
  simp only [mixed, part, Pi.add_apply, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  by_cases h : older i = true <;> simp [h]

/-- Each term already includes its full history under the same parameters
and random masks. The identity applies to any fixed parameter direction. -/
theorem gradient (s : Finset I) (older : I → Bool) (a b : I → ℝ → ℝ) {x da db : ℝ}
    (ha : HasDerivAt (part s older a) da x)
    (hb : HasDerivAt (part s (fun i => !(older i)) b) db x) :
    HasDerivAt (mixed s older a b) (da+db) x := by
  rw [split_loss]
  exact ha.add hb

end
end Diaries
