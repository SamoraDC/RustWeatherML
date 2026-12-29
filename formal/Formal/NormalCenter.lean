import Formal.NormalIntegral
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
The central branch uses only additions of positive terms before
subtracting the central area from one half. The exact remainder is an
even moment of the truncated Gaussian divided by an odd factorial.
-/
namespace NormalCenter
open NormalIntegral MeasureTheory Real Set
noncomputable section

theorem scaled (x : ℝ) :
    pdf x = (√(2*π))⁻¹ * exp (-(1/2)*x^2) := by
  unfold pdf
  rw [show -(x^2)/2 = -(1/2)*x^2 by ring,div_eq_mul_inv,mul_comm]

theorem half : (∫ t in Ioi (0:ℝ), pdf t) = 1/2 := by
  simp_rw [scaled]
  rw [integral_const_mul,integral_gaussian_Ioi,show π/(1/2) = 2*π by ring]
  have : 0 < √(2*π) := by positivity
  field_simp

theorem integrable : IntegrableOn pdf (Ioi (0:ℝ)) := by
  rw [funext scaled]
  exact ((integrable_exp_neg_mul_sq (b:=1/2) (by norm_num)).const_mul _).integrableOn

theorem deriv (x : ℝ) : HasDerivAt pdf (-x*pdf x) x := by
  have d := ((((hasDerivAt_id' x).pow 2).neg.div_const 2).exp).div_const (√(2*π))
  unfold pdf
  convert d using 1
  norm_num
  ring

def term (k : ℕ) (t : ℝ) := t^(2*k)*pdf t
def area (k : ℕ) (x : ℝ) := ∫ t in (0:ℝ)..x, term k t
theorem cont (k : ℕ) : Continuous (term k) := by
  have h : Continuous pdf := continuous_iff_continuousAt.mpr fun t => (deriv t).continuousAt
  exact (continuous_id'.pow _).mul h

theorem complement {x : ℝ} (hx : 0 ≤ x) :
    1/2 - (∫ t in Ioi x, pdf t) = area 0 x := by
  rw [← half,intervalIntegral.integral_Ioi_sub_Ioi integrable hx]
  simp [area,term]

theorem recur (k : ℕ) (x : ℝ) :
    (2*(k:ℝ)+1)*area k x = x^(2*k+1)*pdf x + area (k+1) x := by
  let g := fun t => (2*(k:ℝ)+1)*term k t - term (k+1) t
  have d : ∀ t ∈ uIcc (0:ℝ) x, HasDerivAt (fun v => v^(2*k+1)*pdf v) (g t) t := by
    intro t _
    have h := ((hasDerivAt_id' t).pow (2*k+1)).mul (deriv t)
    convert h using 1
    dsimp [g,term]
    rw [show 2*(k+1) = 2*k+1+1 by omega]
    simp only [Nat.cast_add,Nat.cast_mul,Nat.cast_one,Nat.cast_ofNat,pow_succ]
    ring
  have i := (cont k).intervalIntegrable (μ := volume) 0 x
  have j := (cont (k+1)).intervalIntegrable (μ := volume) 0 x
  have u := i.const_mul (2*(k:ℝ)+1)
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt d (u.sub j)
  dsimp only [g] at h
  rw [intervalIntegral.integral_sub u j,intervalIntegral.integral_const_mul] at h
  rw [zero_pow (by omega : 2*k+1 ≠ 0),zero_mul,sub_zero] at h
  unfold area
  linarith

def denom (k : ℕ) : ℕ → ℕ
  | 0 => 1
  | n+1 => (2*k+1)*denom (k+1) n

def series (x : ℝ) (k : ℕ) : ℕ → ℝ
  | 0 => 0
  | n+1 => (1 + x^2 * series x (k+1) n) / (2*(k:ℝ)+1)

theorem denom_pos (k n : ℕ) : 0 < denom k n := by
  induction n generalizing k with
  | zero => simp [denom]
  | succ n ih =>
    rw [denom]
    exact Nat.mul_pos (by omega) (ih _)

theorem expansion (k n : ℕ) (x : ℝ) :
    area k x = x^(2*k+1)*pdf x*series x k n + area (k+n) x / (denom k n:ℝ) := by
  induction n generalizing k with
  | zero => simp [denom,series]
  | succ n ih =>
    rw [series,denom]
    push_cast
    have e := recur k x
    rw [ih (k+1),show (k+1)+n = k+(n+1) by omega,show 2*(k+1)+1 = (2*k+1)+2 by omega,
        pow_add x (2*k+1) 2] at e
    have h : 0 < (denom (k+1) n:ℝ) := by exact_mod_cast denom_pos (k+1) n
    have z : 0 < 2*(k:ℝ)+1 := by positivity
    field_simp at e ⊢
    linarith

theorem remainder {x : ℝ} (hx : 0 ≤ x) (hx' : x ≤ 2) (k : ℕ) :
    0 ≤ area k x ∧ area k x ≤ 2^(2*k)*(1/2) := by
  have hn : 0 ≤ ∫ t in Ioi x, pdf t := by
    apply setIntegral_nonneg measurableSet_Ioi
    intro t _
    unfold pdf
    positivity
  have small : (∫ t in (0:ℝ)..x, pdf t) ≤ 1/2 := by
    rw [← intervalIntegral.integral_Ioi_sub_Ioi integrable hx,half]
    linarith
  constructor
  · apply intervalIntegral.integral_nonneg hx
    intro t ht
    have h := ht.1
    unfold term pdf
    positivity
  have i := (cont k).intervalIntegrable (μ := volume) 0 x
  have j : Continuous (fun t => (2:ℝ)^(2*k) * pdf t) :=
    continuous_const.mul (continuous_iff_continuousAt.mpr fun t => (deriv t).continuousAt)
  have step : area k x ≤ ∫ t in (0:ℝ)..x, (2:ℝ)^(2*k) * pdf t := by
    apply intervalIntegral.integral_mono_on hx i (j.intervalIntegrable 0 x)
    intro t ht
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ ht.1 (ht.2.trans hx') _)
      (by unfold pdf; positivity)
  rw [intervalIntegral.integral_const_mul] at step
  exact step.trans (mul_le_mul_of_nonneg_left small (by positivity))

private theorem ratio :
    2^50 * 10^17 ≤ 2 * denom 0 25 := by decide +kernel

theorem central_error {x : ℝ} (hx : 0 ≤ x) (hx' : x ≤ 2) :
    0 ≤ (1/2-x*pdf x*series x 0 25) - (∫ t in Ioi x, pdf t) ∧
    (1/2-x*pdf x*series x 0 25) - (∫ t in Ioi x, pdf t) ≤ 1/10^17 := by
  have e := expansion 0 25 x
  rw [← complement hx] at e
  norm_num only [Nat.mul_zero,Nat.zero_add,pow_one] at e
  have r := remainder hx hx' 25
  have pos : (0:ℝ) < (denom 0 25:ℝ) := by exact_mod_cast denom_pos 0 25
  have small : area 25 x / (denom 0 25:ℝ) ≤ 1/10^17 := by
    have a : (2:ℝ)^50 * 10^17 ≤ 2 * (denom 0 25:ℝ) := by exact_mod_cast ratio
    rw [div_le_div_iff₀ pos (by norm_num : (0:ℝ) < 10^17)]
    linarith [r.2]
  constructor <;> linarith [div_nonneg r.1 pos.le]

end
end NormalCenter
