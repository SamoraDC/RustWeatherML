import Formal.Bridge
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination

/-!
A traveling-change hypothesis need not be true. These checks apply to the
calculation before any observations of forecast accuracy. Units are hours, km and °C.
-/
namespace Propagation
noncomputable section
open Finset

/-- A source aligned to a requested future time must already have reported.
Using the same stencil for an earlier time can only move the query back. -/
theorem available (issue b h delay lag shift : ℤ) (hb : b ≤ issue+h)
    (hd : h + lag ≤ delay) (hs : 0 ≤ shift) : b-(delay+shift)+lag ≤ issue := by
  omega

/-- Removing the seasonal increment removes a fixed sensor offset too. -/
theorem offset (x z yesterday earlier c : ℝ) :
    ((x+c)-(z+c))-((yesterday+c)-(earlier+c)) = (x-z)-(yesterday-earlier) := by ring

variable {I : Type} [Fintype I]

def mix (w v : I → ℝ) := (∑ i, w i * v i) / (1 + ∑ i, w i)

theorem numerator (w v : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, |v i| ≤ 1) :
    |∑ i, w i * v i| ≤ ∑ i, w i := by
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul, abs_of_nonneg (hw i)]
  simpa only [mul_one] using mul_le_mul_of_nonneg_left (hv i) (hw i)

theorem mass_nonneg (w : I → ℝ) (hw : ∀ i, 0 ≤ w i) : 0 ≤ ∑ i, w i :=
  sum_nonneg (fun i _ => hw i)

/-- Both within a path and across paths, adding mass at zero bounds the response strictly. -/
theorem shrink (w v : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, |v i| ≤ 1) :
    |mix w v| < 1 := by
  have h := mass_nonneg w hw
  have d : 0 < 1 + ∑ i, w i := by linarith
  rw [mix,abs_div,abs_of_pos d, div_lt_iff₀ d]
  linarith [numerator w v hw hv]

/-- Influence while both stencils still satisfy the minimum support rule. -/
theorem extra_station (p m w x : ℝ) (hm : 0 ≤ m) (hw : 0 ≤ w) (hp : |p| ≤ 1) (hx : |x| ≤ 1) :
    |((1+m)*p+w*x)/(1+m+w)-p| ≤ 2*w/(1+m+w) := by
  have hd : 0 < 1+m+w := by linarith
  rw [div_sub' (ne_of_gt hd)]
  rw [show (1+m)*p+w*x-(1+m+w)*p = w*(x-p) by ring,abs_div, abs_of_pos hd, abs_mul,abs_of_nonneg hw]
  apply div_le_div_of_nonneg_right _ hd.le
  have hh : |x-p| ≤ 2 := by
    rw [sub_eq_add_neg]
    exact (abs_add_le x (-p)).trans (by rw [abs_neg]; linarith)
  nlinarith

/-- When the second station disappears the hard gate is discontinuous.
The loss of one sensor can remove the entire estimate. -/
theorem support_cliff :
    ((1:ℝ)+1)/(1+1+1) - 0 > 1/2 := by norm_num

/-- A single coherent pulse can be sharp, yet the variance over directions is bounded. -/
theorem dispersion_upper (w v : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hv : ∀ i, |v i| ≤ 1) :
    mix w (fun i => v i ^ 2) - (mix w v)^2 ≤ 1 := by
  have bound (i : I) : |v i ^ 2| ≤ 1 := by
    rw [abs_of_nonneg (sq_nonneg _)]
    have h := abs_le.mp (hv i)
    nlinarith [h.1,h.2]
  have q := le_of_lt (shrink w (fun i => v i^2) hw bound)
  linarith [(abs_le.mp q).2, sq_nonneg (mix w v)]

/-- Learned point displacement and relative change of spread share bounded coordinates.
An example is admissible only after checking the budgets, including on deserialization. -/
theorem forecast_limits (a s : ℝ) (hs : 0 < s) (b c : List (ℝ × ℝ))
    (bx : ∀ p ∈ b, |p.2| ≤ 1) (cz : ∀ p ∈ c, |p.2| ≤ 1)
    (hb : ThermalBridge.budget b ≤ 5/2) (hc : ThermalBridge.budget c ≤ 35/100) :
    |(a + ThermalBridge.response b) - a| ≤ 5/2 ∧
    65/100*s ≤ s*(1+ThermalBridge.response c) ∧
    s*(1+ThermalBridge.response c) ≤ 135/100*s := by
  have q := abs_le.mp ((ThermalBridge.response_bound c cz).trans hc)
  refine ⟨?_,?_,?_⟩
  · rw [add_sub_cancel_left]
    exact (ThermalBridge.response_bound b bx).trans hb
  · nlinarith [mul_le_mul_of_nonneg_left q.1 hs.le]
  · nlinarith [mul_le_mul_of_nonneg_left q.2 hs.le]

/-- Each vertex step remains in the two budget sets. -/
theorem convex_budget (w v : I → ℝ) {a lim : ℝ} (ha : 0 ≤ a) (ha' : a ≤ 1)
    (hw : ∑ i, |w i| ≤ lim) (hv : ∑ i, |v i| ≤ lim) :
    ∑ i, |(1-a)*w i+a*v i| ≤ lim := by
  have hb : 0 ≤ 1-a := by linarith
  calc
    _ ≤ ∑ i, ((1-a)*|w i|+a*|v i|) := by
      apply sum_le_sum
      intro i _
      have t := abs_add_le ((1-a)*w i) (a*v i)
      rwa [abs_mul, abs_mul, abs_of_nonneg hb, abs_of_nonneg ha] at t
    _ ≤ lim := by
      rw [sum_add_distrib,← mul_sum,← mul_sum]
      linarith [mul_le_mul_of_nonneg_left hw hb, mul_le_mul_of_nonneg_left hv ha]

/-- Linear oracle for nonnegative mass ≤ B. Include zero among the candidate vertices. -/
theorem positive_oracle (w g : I → ℝ) {r B : ℝ} (hr : r ≤ 0)
    (hg : ∀ i, r ≤ g i) (hw : ∀ i, 0 ≤ w i) (hb : ∑ i, w i ≤ B) :
    B*r ≤ ∑ i, w i*g i := by
  calc
    _ ≤ (∑ i,w i)*r := mul_le_mul_of_nonpos_right hb hr
    _ ≤ _ := by
      rw [sum_mul]
      exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hg i) (hw i)

/-- Linear oracle for signed mass in the ℓ₁ ball. -/
theorem signed_oracle (w g : I → ℝ) {r B : ℝ} (hr : 0 ≤ r)
    (hg : ∀ i, |g i| ≤ r) (hb : ∑ i, |w i| ≤ B) :
    -(B*r) ≤ ∑ i, w i*g i := by
  have q : |∑ i,w i*g i| ≤ B*r := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    apply le_trans _ (mul_le_mul_of_nonneg_right hb hr)
    rw [sum_mul]
    exact sum_le_sum fun i _ => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hg i) (abs_nonneg _)
  exact (abs_le.mp q).1

/-- Conditional certificate: an approximate supporting inequality and oracle value
give an explicit bound on remaining training improvement. No generalization conclusion. -/
theorem gap_bound (value competitor at_current linear_competitor minimum err : ℝ)
    (tangent : value + (linear_competitor-at_current) - err ≤ competitor)
    (oracle : minimum ≤ linear_competitor) :
    value-competitor ≤ at_current-minimum+err := by linarith

end
end Propagation
