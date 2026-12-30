import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
Exact-real support certificate for a Gaussian location and positive scale.
The two constants can be any nonnegative density multiplier and any scale charge.
For Gaussian CRPS they are 1/√(2π) and 1/√π. Constants are not approximated in this proof.
-/
namespace NormalRisk
noncomputable section
open MeasureTheory Set
open scoped Topology

def density (k x : ℝ) := k * Real.exp (-(x^2)/2)
def slope (k z : ℝ) := ∫ x in (0:ℝ)..z, 2*density k x
def fee (k c z : ℝ) := 2*density k z-c
def plane (k c y x : ℝ) := y*slope k x + fee k c x
def score (k c e s : ℝ) := e*slope k (e/s)+s*fee k c (e/s)

theorem density_deriv (k x : ℝ) : HasDerivAt (density k) (-x*density k x) x := by
  have q : HasDerivAt (fun y : ℝ => -(y^2)/2) (-x) x := by
    convert ((hasDerivAt_pow 2 x).neg.div_const 2) using 1
    norm_num
    ring
  convert q.exp.const_mul k using 1 <;> first | rfl | (unfold density; ring)

theorem slope_deriv (k x : ℝ) : HasDerivAt (slope k) (2*density k x) x := by
  have con : Continuous (fun u => 2*density k u) := by
    exact continuous_iff_continuousAt.mpr fun u => ((density_deriv k u).const_mul 2).continuousAt
  exact intervalIntegral.integral_hasDerivAt_right
    (con.intervalIntegrable 0 x) (con.stronglyMeasurableAtFilter volume (𝓝 x)) con.continuousAt

theorem plane_deriv (k c y x : ℝ) :
    HasDerivAt (plane k c y) ((y-x)*(2*density k x)) x := by
  convert ((slope_deriv k x).const_mul y).add
    (((density_deriv k x).const_mul 2).sub_const c) using 1 <;> first | rfl | ring

/-- Each tangent plane is bounded above by evaluating at the true standardized residual. -/
theorem support {k : ℝ} (hk : 0 ≤ k) (c y x : ℝ) :
    plane k c y x ≤ plane k c y y := by
  have con : Continuous (plane k c y) :=
    continuous_iff_continuousAt.mpr fun u => (plane_deriv k c y u).continuousAt
  have df : Differentiable ℝ (plane k c y) := fun u => (plane_deriv k c y u).differentiableAt
  have pos : ∀ u, 0 ≤ 2*density k u := fun u => by unfold density; positivity
  rcases le_total x y with h | h
  · have mon : MonotoneOn (plane k c y) (Iic y) := by
      apply monotoneOn_of_deriv_nonneg (convex_Iic y) con.continuousOn df.differentiableOn
      intro u hu
      rw [(plane_deriv k c y u).deriv]
      exact mul_nonneg (sub_nonneg.mpr (show u ≤ y from interior_subset hu)) (pos u)
    exact mon (mem_Iic.mpr h) (mem_Iic.mpr le_rfl) h
  · have mon : AntitoneOn (plane k c y) (Ici y) := by
      apply antitoneOn_of_deriv_nonpos (convex_Ici y) con.continuousOn df.differentiableOn
      intro u hu
      rw [(plane_deriv k c y u).deriv]
      exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (show y ≤ u from interior_subset hu)) (pos u)
    exact mon (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h

theorem score_plane {k t : ℝ} (hk : 0 ≤ k) (ht : 0 < t) (c e s b : ℝ) :
    score k c e s + slope k (e/s)*(b-e) + fee k c (e/s)*(t-s) ≤ score k c b t := by
  have h := mul_le_mul_of_nonneg_left (support hk c (b/t) (e/s)) ht.le
  unfold plane at h
  have htq : t * (b/t) = b := by field_simp
  rw [mul_add,mul_add,← mul_assoc t (b/t),htq,← mul_assoc t (b/t),htq] at h
  unfold score
  linarith

/-- Exact quadratic/linear form of the uniform-jitter absolute score. -/
def rounded (e : ℝ) := if e < -1/2 then -e else if e > 1/2 then e else e^2+1/4
def response (e : ℝ) := if e < -1/2 then -1 else if e > 1/2 then 1 else 2*e

theorem response_bounds (e : ℝ) : -1 ≤ response e ∧ response e ≤ 1 := by
  unfold response
  split_ifs <;> constructor <;> linarith

theorem response_identity (e : ℝ) :
    rounded e = response e * e + (1-response e^2)/4 := by
  unfold rounded response
  split_ifs <;> ring

theorem envelope {r : ℝ} (hl : -1 ≤ r) (hh : r ≤ 1) (b : ℝ) :
    r*b+(1-r^2)/4 ≤ rounded b := by
  unfold rounded
  split_ifs with h j
  · nlinarith [sq_nonneg (r+1),mul_nonneg (show 0 ≤ r+1 by linarith) (show 0 ≤ -b-1/2 by linarith)]
  · nlinarith [sq_nonneg (r-1),mul_nonneg (show 0 ≤ 1-r by linarith) (show 0 ≤ b-1/2 by linarith)]
  · nlinarith [sq_nonneg (2*b-r)]

theorem rounded_plane (e b : ℝ) : rounded e + response e * (b-e) ≤ rounded b := by
  rw [response_identity e]
  have h := response_bounds e
  linarith [envelope h.1 h.2 b]

def objective (k c e s : ℝ) := (1/2)*score k c e s + (2/5)*rounded e + (1/20)*e^2

/-- The exact joint loss has the supporting gradient used by the bounded learner. -/
theorem objective_plane {k t : ℝ} (hk : 0 ≤ k) (ht : 0 < t) (c e s b : ℝ) :
    objective k c e s +
      ((1/2)*slope k (e/s) + (2/5)*response e + (1/10)*e)*(b-e) +
      (1/2)*fee k c (e/s)*(t-s) ≤ objective k c b t := by
  unfold objective
  linarith [score_plane hk ht c e s b, rounded_plane e b, sq_nonneg (b-e)]

end
end NormalRisk
