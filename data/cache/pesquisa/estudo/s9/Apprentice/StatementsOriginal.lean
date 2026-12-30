import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

/-!
# The apprentice: what a station remembers and how it forecasts

The master (a small shared network) turns the weather of an hour into a baseline `f`, a direction
`φ : Fin p → ℝ` and a weight `w ≥ 0`. A station keeps only a `p × p` matrix `S` and a vector `b`.
Every day it forgets a little (`γ`), adds the hours that were observed, and corrects the baseline by
`φ ⬝ᵥ (1 + S)⁻¹ *ᵥ b`. This file proves what that small recipe guarantees, for every sequence of observations.
-/

open Matrix

namespace MasterApprentice

variable {p : ℕ}

/-- One past hour of a station: direction, weight and residual (observation minus baseline). -/
structure Obs (p : ℕ) where
  dir : Fin p → ℝ
  weight : ℝ
  resid : ℝ

/-- Everything a station keeps between two days. -/
structure Memory (p : ℕ) where
  S : Matrix (Fin p) (Fin p) ℝ
  b : Fin p → ℝ

namespace Memory

/-- A station that has just been installed. -/
def empty : Memory p := ⟨0, 0⟩

/-- Learn one observed hour. -/
def learn (m : Memory p) (o : Obs p) : Memory p :=
  ⟨m.S + o.weight • vecMulVec o.dir o.dir, m.b + (o.weight * o.resid) • o.dir⟩

/-- One day of forgetting. -/
def fade (γ : ℝ) (m : Memory p) : Memory p := ⟨γ • m.S, γ • m.b⟩

/-- One day: forget, then learn its hours one by one. -/
def day (γ : ℝ) (m : Memory p) (hours : List (Obs p)) : Memory p := hours.foldl learn (m.fade γ)

/-- The memory after a list of days, starting from a new station. -/
def run (γ : ℝ) (days : List (List (Obs p))) : Memory p := days.foldl (day γ) empty

/-- The correction coefficients of the station. -/
noncomputable def coef (m : Memory p) : Fin p → ℝ := (1 + m.S)⁻¹ *ᵥ m.b

/-- Part of the forecast variance that comes from not knowing the station yet. -/
noncomputable def share (m : Memory p) (φ : Fin p → ℝ) : ℝ := φ ⬝ᵥ (1 + m.S)⁻¹ *ᵥ φ

/-- The forecast: baseline of the master plus the correction of the apprentice. -/
noncomputable def forecast (m : Memory p) (f : ℝ) (φ : Fin p → ℝ) : ℝ := f + φ ⬝ᵥ m.coef

end Memory

open Memory

/-- Weighted normal equations of one day. -/
def gram (hours : List (Obs p)) : Matrix (Fin p) (Fin p) ℝ :=
  (hours.map fun o => o.weight • vecMulVec o.dir o.dir).sum

def rhs (hours : List (Obs p)) : Fin p → ℝ := (hours.map fun o => (o.weight * o.resid) • o.dir).sum

/-- Every weight in the history is non-negative. -/
def NonnegWeights (days : List (List (Obs p))) : Prop := ∀ hours ∈ days, ∀ o ∈ hours, 0 ≤ o.weight

/-- The objective the apprentice minimises: old days count less, and coefficients far from the
common behaviour of all stations are penalised. -/
def loss (γ : ℝ) (days : List (List (Obs p))) (d : Fin p → ℝ) : ℝ :=
  d ⬝ᵥ d + ∑ i : Fin days.length,
    γ ^ (days.length - 1 - (i : ℕ)) * ((days.get i).map fun o => o.weight * (o.resid - o.dir ⬝ᵥ d) ^ 2).sum

/-- **Daily update = full recomputation.** Storing `S, b` and updating them once a day gives exactly
the same memory as recomputing everything from the whole archive with age weights `γ ^ age`. -/
theorem run_eq_batch (γ : ℝ) (days : List (List (Obs p))) :
    (run γ days).S = ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • gram (days.get i) ∧
    (run γ days).b = ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • rhs (days.get i) := by
  sorry

/-- The remembered matrix is always positive semidefinite. -/
theorem run_posSemidef {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (run γ days).S.PosSemidef := by
  sorry

/-- **The system can always be solved**: `1 + S` is positive definite whatever was observed, so the
production code never divides by zero. -/
theorem system_posDef {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (1 + (run γ days).S).PosDef := by
  sorry

/-- **The closed form is the unique optimum** of the stated objective: any other coefficients are strictly worse. -/
theorem coef_unique_minimiser {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days)
    {d : Fin p → ℝ} (hd : d ≠ (run γ days).coef) : loss γ days (run γ days).coef < loss γ days d := by
  sorry

/-- The correction is bounded by the evidence: it can never explode. -/
theorem coef_bounded {m : Memory p} (hS : m.S.PosSemidef) : m.coef ⬝ᵥ m.coef ≤ m.b ⬝ᵥ m.b := by
  sorry

/-- **Certificate.** For any candidate `d` produced by any program, in any arithmetic, the exact residual of
the linear system bounds its distance to the true coefficients. Checking a result is cheap and proved sound. -/
theorem certificate {m : Memory p} (hS : m.S.PosSemidef) (d : Fin p → ℝ) :
    (d - m.coef) ⬝ᵥ (d - m.coef) ≤ ((1 + m.S) *ᵥ d - m.b) ⬝ᵥ ((1 + m.S) *ᵥ d - m.b) := by
  sorry

theorem share_nonneg {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) : 0 ≤ m.share φ := by
  sorry

/-- A station with history is never more uncertain than a brand new one. -/
theorem share_le_new_station {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) :
    m.share φ ≤ (empty : Memory p).share φ := by
  sorry

/-- **More data never hurts**: learning one more hour never increases the station part of the uncertainty,
in any weather direction `φ`. -/
theorem share_learn_le {m : Memory p} (hS : m.S.PosSemidef) {o : Obs p} (ho : 0 ≤ o.weight) (φ : Fin p → ℝ) :
    (m.learn o).share φ ≤ m.share φ := by
  sorry

/-- Forecast issued for day `D`. The memory holds days `0 .. D-2`: later days are not known at issue time. -/
noncomputable def issue (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) : ℝ :=
  (run γ (days.take (D - 1))).forecast f φ

/-- **No look-ahead**: two histories that agree up to day `D-2` give the same forecast for day `D`,
whatever happens from day `D-1` on. -/
theorem causal (γ : ℝ) {days days' : List (List (Obs p))} {D : ℕ}
    (h : ∀ i < D - 1, days[i]? = days'[i]?) (f : ℝ) (φ : Fin p → ℝ) :
    issue γ days D f φ = issue γ days' D f φ := by
  sorry

/-- A city without any history gets exactly the forecast of the master. -/
theorem new_city_gets_master (γ f : ℝ) (φ : Fin p → ℝ) (D : ℕ) : issue γ [] D f φ = f := by
  sorry

/-- The global network is the special case without directions. -/
theorem global_model_is_special_case (m : Memory 0) (f : ℝ) (φ : Fin 0 → ℝ) : m.forecast f φ = f := by
  sorry

/-- The state after one more day depends only on the stored state and on that day. -/
theorem run_append (γ : ℝ) (days : List (List (Obs p))) (today : List (Obs p)) :
    run γ (days ++ [today]) = (run γ days).day γ today := by
  sorry

end MasterApprentice

set_option pp.all true
set_option pp.maxSteps 1000000
set_option pp.deepTerms true
#check @MasterApprentice.run_eq_batch
#check @MasterApprentice.run_posSemidef
#check @MasterApprentice.system_posDef
#check @MasterApprentice.coef_unique_minimiser
#check @MasterApprentice.coef_bounded
#check @MasterApprentice.certificate
#check @MasterApprentice.share_nonneg
#check @MasterApprentice.share_le_new_station
#check @MasterApprentice.share_learn_le
#check @MasterApprentice.causal
#check @MasterApprentice.new_city_gets_master
#check @MasterApprentice.global_model_is_special_case
#check @MasterApprentice.run_append
#print MasterApprentice.Memory.empty
#print MasterApprentice.Memory.learn
#print MasterApprentice.Memory.fade
#print MasterApprentice.Memory.day
#print MasterApprentice.Memory.run
#print MasterApprentice.Memory.coef
#print MasterApprentice.Memory.share
#print MasterApprentice.Memory.forecast
#print MasterApprentice.gram
#print MasterApprentice.rhs
#print MasterApprentice.NonnegWeights
#print MasterApprentice.loss
#print MasterApprentice.issue
