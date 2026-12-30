import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# What can be identified from recent temperature reports?

The formulas use exact reals. They certify the estimator's algebra under its stated
domain, without assuming that a true event is in fact a shift of the forecast.
The unrestricted optimum is before saturation. No theorem identifies a physical
cause using a temperature series alone.
-/

namespace ThermalBridge

noncomputable section

/-- A first-order description at slope v, level offset a and displacement d. -/
def signal (a d v : ℝ) : ℝ := a + d*v

/-- An exactly constant velocity gives infinitely many equivalent explanations. -/
theorem flat_ambiguity (a d v extra : ℝ) :
    signal a d v = signal (a - extra*v) (d + extra) v := by
  unfold signal
  ring

/-- Two unequal velocities identify both parameters in the exact, noiseless model. -/
theorem identified {a b d e v w : ℝ} (h : v ≠ w)
    (h₁ : signal a d v = signal b e v) (h₂ : signal a d w = signal b e w) :
    a = b ∧ d = e := by
  unfold signal at h₁ h₂
  have eq : (d-e)*(v-w) = 0 := by linarith
  have de := sub_eq_zero.mp ((mul_eq_zero.mp eq).resolve_right (sub_ne_zero.mpr h))
  subst e
  exact ⟨by linarith, rfl⟩

/-- Centered least squares after eliminating the intercept. E is the error variance,
C the error-slope covariance, and V the slope variance. The ridge is 1/4. -/
def cost (E C V d : ℝ) := E - 2*C*d + (V + 1/4)*d^2
def phase (C V : ℝ) := C/(V+1/4)

theorem normal {V : ℝ} (h : 0 ≤ V) (C : ℝ) : phase C V * (V+1/4) = C := by
  exact div_mul_cancel₀ C (by linarith)

theorem cost_gap (E C V d : ℝ) (h : 0 ≤ V) :
    cost E C V d - cost E C V (phase C V) = (V+1/4) * (d - phase C V)^2 := by
  unfold cost
  have r := normal h C
  have t := congrArg (fun x : ℝ => x * (2*(d - phase C V))) r
  linarith

theorem unique_phase (E C V d : ℝ) (h : 0 ≤ V) (hn : d ≠ phase C V) :
    cost E C V (phase C V) < cost E C V d := by
  have p := mul_pos (show 0 < V + (1:ℝ)/4 by linarith) (sq_pos_of_ne_zero (sub_ne_zero.mpr hn))
  linarith [cost_gap E C V d h]

/-- At zero variance the phase is zero whenever the centered covariance is zero. -/
theorem stationary : phase 0 0 = 0 := zero_div _

theorem evidence_bounds {V : ℝ} (h : 0 ≤ V) :
    0 ≤ V / (V + 1/4) ∧ V / (V + 1/4) < 1 := by
  have p : 0 < V + (1:ℝ)/4 := by linarith
  exact ⟨div_nonneg h p.le, (div_lt_one p).mpr (by linarith)⟩

/-- Pre-clipping. Cauchy-Schwarz (or an independently verified certificate)
C² ≤ V E implies d² ≤ E, since (V+1/4)² - V = (V-1/4)². -/
theorem phase_energy {E V C : ℝ} (hE : 0 ≤ E) (hV : 0 ≤ V) (certificate : C^2 ≤ V*E) :
    (phase C V)^2 ≤ E := by
  have hp : 0 < (V+(1:ℝ)/4)^2 := sq_pos_of_pos (by linarith)
  have g : V ≤ (V+(1:ℝ)/4)^2 := by linarith [sq_nonneg (V-(1:ℝ)/4)]
  unfold phase
  rw [div_pow]
  apply (div_le_iff₀ hp).mpr
  exact certificate.trans (by simpa only [mul_comm E] using mul_le_mul_of_nonneg_right g hE)

/-- One inner-product component per pair. The caller has bounded every feature. -/
def response : List (ℝ × ℝ) → ℝ
  | [] => 0
  | (w,x) :: rest => w*x + response rest

def budget : List (ℝ × ℝ) → ℝ
  | [] => 0
  | (w,_) :: rest => |w| + budget rest

theorem response_bound (rows : List (ℝ × ℝ)) (bounded : ∀ p ∈ rows, |p.2| ≤ 1) :
    |response rows| ≤ budget rows := by
  induction rows with
  | nil => simp [budget, response]
  | cons pair rest ih =>
    obtain ⟨w,x⟩ := pair
    have hx : |x| ≤ 1 := bounded (w,x) (by simp)
    have tail : ∀ p ∈ rest, |p.2| ≤ 1 := fun p hp => bounded p (by simp [hp])
    have hw : |w*x| ≤ |w| := by
      rw [abs_mul]
      simpa only [mul_one] using mul_le_mul_of_nonneg_left hx (abs_nonneg w)
    exact (abs_add_le _ _).trans (add_le_add hw (ih tail))

/-- Even a previously unseen input cannot yield a nonpositive scale if the imported
coefficients obey their budget and the feature map respects its declared range. -/
theorem scale_limits (rows : List (ℝ × ℝ)) (bounded : ∀ p ∈ rows, |p.2| ≤ 1)
    (cap : budget rows ≤ 17/20) {s : ℝ} (hs : 0 < s) :
    0 < s * (1 + response rows) ∧ 3/20 * s ≤ s * (1 + response rows) ∧
    s * (1 + response rows) ≤ 37/20 * s := by
  obtain ⟨hl,hu⟩ := abs_le.mp ((response_bound rows bounded).trans cap)
  have lo := mul_le_mul_of_nonneg_left hl hs.le
  have hi := mul_le_mul_of_nonneg_left hu hs.le
  exact ⟨by linarith, by linarith, by linarith⟩

theorem unconstrained_scale_risk :
    ∃ rows : List (ℝ × ℝ), (∀ p ∈ rows, |p.2| ≤ 1) ∧ 1 + response rows < 0 := by
  refine ⟨[(-2,1)], ?_, ?_⟩
  · simp
  · simp [response]

end
end ThermalBridge
