import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-! # Checking the actual training loss before accepting a leaf

The realized score increment after shrinkage is v. The certificate works
even when v is not the ideal quotient. The gradients and logistic scores
are real numbers here. No bound on future test loss follows.
-/
namespace TreeRisk
open Set Finset
noncomputable section

def prob (x : ℝ) := Real.exp x / (1+Real.exp x)
def loss (y x : ℝ) := Real.log (1+Real.exp x) - y*x

theorem prob_eq (x : ℝ) : prob x = 1/(1+Real.exp (-x)) := by
  rw [Real.exp_neg]
  unfold prob
  field_simp
  ring

theorem loss_grad (x y : ℝ) : HasDerivAt (loss y) (prob x-y) x := by
  have hd := ((Real.hasDerivAt_exp x).const_add 1).log (by positivity)
  unfold loss prob
  convert hd.sub ((hasDerivAt_id' x).const_mul y) using 1
  ring

theorem prob_grad (x : ℝ) : HasDerivAt prob (prob x*(1-prob x)) x := by
  have d := Real.hasDerivAt_exp x
  convert d.div (d.const_add 1) (by positivity) using 1
  · rfl
  unfold prob
  field_simp

theorem curvature (x : ℝ) : prob x*(1-prob x) ≤ 1/4 := by
  nlinarith [sq_nonneg (prob x - 1/2)]

def gap (y x u : ℝ) :=
  loss y x + (prob x-y)*(u-x) + (u-x)^2/8 - loss y u

def direction (x u : ℝ) := prob x + (u-x)/4 - prob u

theorem gap_grad (y x u : ℝ) : HasDerivAt (gap y x) (direction x u) u := by
  have d := (hasDerivAt_id' u).sub_const x
  have left := (d.const_mul (prob x-y)).const_add (loss y x)
  have right := (d.pow 2).div_const 8
  convert (left.add right).sub (loss_grad u y) using 1
  · rfl
  unfold direction
  norm_num
  ring

theorem direction_grad (x u : ℝ) :
    HasDerivAt (direction x) (1/4 - prob u*(1-prob u)) u := by
  exact ((((hasDerivAt_id' u).sub_const x).div_const 4).const_add (prob x)).sub (prob_grad u)

theorem global_majorant (x y v : ℝ) :
    loss y (x+v) - loss y x ≤ (prob x-y)*v + v^2/8 := by
  have mono : Monotone (direction x) := by
    apply monotone_of_deriv_nonneg (fun z => (direction_grad x z).differentiableAt)
    intro z
    rw [(direction_grad x z).deriv]
    exact sub_nonneg.mpr (curvature z)
  have zero : direction x x = 0 := by simp [direction]
  have con : Continuous (gap y x) :=
    continuous_iff_continuousAt.mpr fun z => (gap_grad y x z).continuousAt
  have df : Differentiable ℝ (gap y x) := fun z => (gap_grad y x z).differentiableAt
  have goal : gap y x x ≤ gap y x (x+v) := by
    rcases le_total x (x+v) with h | h
    · have m : MonotoneOn (gap y x) (Ici x) := by
        apply monotoneOn_of_deriv_nonneg (convex_Ici x) con.continuousOn df.differentiableOn
        intro z hz
        rw [(gap_grad y x z).deriv,← zero]
        exact mono (interior_subset hz)
      exact m (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h
    · have m : AntitoneOn (gap y x) (Iic x) := by
        apply antitoneOn_of_deriv_nonpos (convex_Iic x) con.continuousOn df.differentiableOn
        intro z hz
        rw [(gap_grad y x z).deriv,← zero]
        exact mono (interior_subset hz)
      exact m (mem_Iic.mpr h) (mem_Iic.mpr le_rfl) h
  unfold gap at goal
  linarith

variable {I : Type*} [Fintype I]

def total (x y : I → ℝ) (v : ℝ) := ∑ i, (loss (y i) (x i + v) - loss (y i) (x i))
def residual (x y : I → ℝ) := ∑ i, (y i-prob (x i))

theorem summed (x y : I → ℝ) (v : ℝ) :
    total x y v ≤ -(residual x y)*v + Fintype.card I*v^2/8 := by
  unfold total residual
  refine (sum_le_sum (fun i _ => global_majorant (x i) (y i) v)).trans ?_
  rw [sum_add_distrib,← sum_mul,sum_sub_distrib,sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul]
  apply le_of_eq
  ring

/-- Uses the actual stored increment interpreted exactly. A negative margin
only means this sufficient condition fails. -/
theorem step_safe (x y : I → ℝ) (v : ℝ)
    (ok : Fintype.card I*v^2 ≤ 8*residual x y*v) :
    total x y v ≤ 0 := by linarith [summed x y v]

/-- An upper bound on shrinkage *before* rounding. If curvature nearly
vanishes, the rate required for a universal guarantee can be tiny. -/
theorem ideal_step (x y : I → ℝ) {q r : ℝ} (pos : 0 < q) (rate : 0 ≤ r)
    (enough : Fintype.card I*r ≤ 8*q) :
    total x y (r*(residual x y/q)) ≤ 0 := by
  apply step_safe
  have h := mul_le_mul_of_nonneg_right enough
    (show 0 ≤ r*(residual x y)^2 by positivity)
  field_simp
  linarith

theorem fallback (x y : I → ℝ) (n : ℝ) (pos : 0 < n)
    (count : n = Fintype.card I) :
    total x y (4*residual x y/n) ≤ 0 := by
  apply step_safe
  rw [← count]
  field_simp
  nlinarith [sq_nonneg (residual x y)]

/-- Derivative of the penalized objective of the precipitation offset. -/
def derivative (x y : I → ℝ) (s : ℝ) := (∑ i, (y i - prob (x i+s))) - s

theorem prob_mem (x : ℝ) : 0 ≤ prob x ∧ prob x ≤ 1 := by
  unfold prob
  constructor
  · positivity
  · apply (div_le_iff₀ (by positivity)).mpr
    linarith

theorem increasing : Monotone prob := by
  apply monotone_of_deriv_nonneg (fun z => (prob_grad z).differentiableAt)
  intro z
  rw [(prob_grad z).deriv]
  exact mul_nonneg (prob_mem z).1 (sub_nonneg.mpr (prob_mem z).2)

theorem bracket (x y : I → ℝ) (binary : ∀ i, 0 ≤ y i ∧ y i ≤ 1) :
    0 ≤ derivative x y (-(Fintype.card I:ℝ)) ∧ derivative x y (Fintype.card I) ≤ 0 := by
  let n : ℝ := Fintype.card I
  have lo := sum_le_sum (s := univ) (fun (i : I) _ =>
    (show (-1:ℝ) ≤ y i - prob (x i + -n) by linarith [(binary i).1,(prob_mem (x i + -n)).2]))
  have hi := sum_le_sum (s := univ) (fun (i : I) _ =>
    (show y i - prob (x i + n) ≤ (1:ℝ) by linarith [(binary i).2,(prob_mem (x i + n)).1]))
  simp only [sum_const, card_univ, nsmul_eq_mul, mul_one,mul_neg, n] at lo hi
  unfold derivative
  constructor <;> linarith

/-- If the derivative is known with small residual, the error in the
offset cannot exceed that residual. This also implies at most one root. -/
theorem derivative_separation (x y : I → ℝ) {s t : ℝ} (h : s ≤ t) :
    t-s ≤ derivative x y s - derivative x y t := by
  have hmono := sum_le_sum (s := univ) (fun (i : I) _ =>
    sub_le_sub_left (increasing (add_le_add_right h (x i))) (y i))
  unfold derivative
  linarith

theorem root (x y : I → ℝ) (binary : ∀ i, 0 ≤ y i ∧ y i ≤ 1) :
    ∃! s : ℝ, derivative x y s = 0 := by
  let n : ℝ := Fintype.card I
  have c : Continuous prob := continuous_iff_continuousAt.mpr
    (fun u => (prob_grad u).continuousAt)
  have con : Continuous (derivative x y) := by
    unfold derivative
    exact (continuous_finsetSum _ fun i _ => continuous_const.sub
      (c.comp (continuous_const.add continuous_id))).sub continuous_id
  have nn : 0 ≤ n := by unfold n; positivity
  obtain ⟨s,_,hs⟩ := intermediate_value_Icc' (show -n ≤ n by linarith)
    con.continuousOn (show (0:ℝ) ∈ Set.Icc _ _ from ⟨(bracket x y binary).2,(bracket x y binary).1⟩)
  refine ⟨s,hs,fun t ht => ?_⟩
  rcases le_total t s with h | h
  · linarith [derivative_separation x y h]
  · linarith [derivative_separation x y h]

theorem squared_change (x y v : ℝ) :
    (y-(x+v))^2 - (y-x)^2 = v^2 - 2*(y-x)*v := by ring

theorem squared_safe (x y : I → ℝ) (v : ℝ)
    (ok : Fintype.card I*v^2 ≤ 2*(∑ i, (y i-x i))*v) :
    ∑ i, ((y i-(x i+v))^2 - (y i-x i)^2) ≤ 0 := by
  simp_rw [squared_change]
  rw [sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul,← sum_mul,← mul_sum]
  linarith

end
end TreeRisk
