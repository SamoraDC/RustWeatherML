import Formal.NormalTails
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
A proof of the specific Laplace expansion used in training. The integrals
are over an ordinary real normal density. Integration by parts gives a
*positive* exact residual for each finite continued fraction. Thus the
error bound in NormalTails applies before any floating-point rounding,
without assuming the infinite fraction or a special function oracle.
-/
open Real Set MeasureTheory Filter
open scoped Topology

namespace NormalIntegral
noncomputable section

def pdf (x : ℝ) := exp (-(x^2)/2) / √(2*π)
def kernel (x : ℝ) (n : ℕ) (t : ℝ) := t^n * exp (-x*t - t^2/2)
def moment (x : ℝ) (n : ℕ) := ∫ t in Ioi (0 : ℝ), kernel x n t

theorem valid {x : ℝ} (hx : 2 ≤ x) (n : ℕ) :
    Integrable (kernel x n) (volume.restrict (Ioi (0:ℝ))) := by
  have g := integrableOn_rpow_mul_exp_neg_mul_sq (b := 1/2) (s := (n:ℝ))
    (by norm_num) (by have h := Nat.cast_nonneg (α := ℝ) n; linarith)
  simp only [rpow_natCast] at g
  apply Integrable.mono' g
  · exact (show Continuous (kernel x n) by unfold kernel; fun_prop).aestronglyMeasurable
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
  have ht' : (0:ℝ) ≤ t := (mem_Ioi.mp ht).le
  dsimp [kernel]
  rw [abs_of_nonneg (by positivity)]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (by positivity)
  nlinarith

theorem vanishes {x : ℝ} (hx : 2 ≤ x) (n : ℕ) :
    Tendsto (kernel x n) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero n) ?_ ?_
  · filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht
    dsimp [kernel]
    positivity
  filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht
  dsimp [kernel]
  exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith [sq_nonneg t]))
    (by positivity)

theorem nonneg (x : ℝ) (n : ℕ) : 0 ≤ moment x n := by
  apply setIntegral_nonneg measurableSet_Ioi
  intro t ht
  have : 0 < t := ht
  unfold kernel
  positivity

theorem change (x t : ℝ) :
    HasDerivAt (fun t => exp (-x*t-t^2/2)) ((-x-t)*exp (-x*t-t^2/2)) t := by
  have h := (((hasDerivAt_id' t).const_mul (-x)).sub
    (((hasDerivAt_id' t).pow 2).div_const 2)).exp
  convert h using 1
  norm_num
  ring

theorem base {x : ℝ} (hx : 2 ≤ x) :
    x * moment x 0 + moment x 1 = 1 := by
  let g := fun t => -(x * kernel x 0 t + kernel x 1 t)
  have d : ∀ t ∈ Ici (0:ℝ), HasDerivAt (kernel x 0) (g t) t := by
    intro t _
    convert change x t using 1
    · funext u
      simp [kernel]
    · simp only [g,kernel,pow_zero,one_mul,pow_one]
      ring
  have i := (valid hx 0).const_mul x
  have j := valid hx 1
  have h := integral_Ioi_of_hasDerivAt_of_tendsto' d (i.add j).neg (vanishes hx 0)
  dsimp only [g] at h
  rw [integral_neg, integral_add i j, integral_const_mul] at h
  have a : kernel x 0 0 = 1 := by simp [kernel]
  rw [a] at h
  unfold moment
  linarith

theorem recurrence {x : ℝ} (hx : 2 ≤ x) (n : ℕ) :
    x * moment x (n+1) + moment x (n+2) = ((n:ℝ)+1)*moment x n := by
  let g := fun t => ((n:ℝ)+1)*kernel x n t - (x*kernel x (n+1) t + kernel x (n+2) t)
  have d : ∀ t ∈ Ici (0:ℝ), HasDerivAt (kernel x (n+1)) (g t) t := by
    intro t _
    have h := ((hasDerivAt_id' t).pow (n+1)).mul (change x t)
    unfold kernel
    convert h using 1
    simp only [g,kernel,Nat.add_sub_cancel,Nat.cast_add,Nat.cast_one,Pi.pow_apply,pow_succ]
    ring
  have i := (valid hx n).const_mul ((n:ℝ)+1)
  have j := (valid hx (n+1)).const_mul x
  have k := valid hx (n+2)
  have h := integral_Ioi_of_hasDerivAt_of_tendsto' d (i.sub (j.add k)) (vanishes hx (n+1))
  dsimp only [g] at h
  have jk : Integrable (fun u => x*kernel x (n+1) u + kernel x (n+2) u)
      (volume.restrict (Ioi (0:ℝ))) := j.add k
  rw [integral_sub i jk, integral_add j k, integral_const_mul,
      integral_const_mul] at h
  have a : kernel x (n+1) 0 = 0 := by simp [kernel]
  rw [a] at h
  unfold moment
  linarith

theorem pos {x : ℝ} (hx : 2 ≤ x) (n : ℕ) : 0 < moment x n := by
  have pair (k : ℕ) (hm : moment x k = 0) : moment x (k+1) = 0 := by
    have h := recurrence hx k
    rw [hm, mul_zero] at h
    nlinarith [nonneg x (k+1),nonneg x (k+2)]
  induction n with
  | zero =>
    by_contra! hn
    have hz := le_antisymm hn (nonneg x 0)
    have h := base hx
    rw [hz,pair 0 hz] at h
    norm_num at h
  | succ n ih =>
    by_contra! hn
    have hz := le_antisymm hn (nonneg x (n+1))
    have h := recurrence hx n
    rw [hz,pair (n+1) hz] at h
    have : 0 < ((n:ℝ)+1)*moment x n := by positivity
    linarith

theorem exact_fraction {x : ℝ} (hx : 2 ≤ x) (n : ℕ) :
    NormalTails.frac x n (moment x (n+1) / moment x n) = moment x 0 := by
  induction n with
  | zero =>
    rw [NormalTails.frac]
    have h := pos hx 0
    have u : 0 < x + moment x 1 / moment x 0 :=
      add_pos (by linarith) (div_pos (pos hx 1) h)
    apply (div_eq_iff u.ne').mpr
    field_simp
    nlinarith [base hx]
  | succ n ih =>
    have p := pos hx n
    have q := pos hx (n+1)
    have r := pos hx (n+2)
    have u : 0 < x + moment x (n+2) / moment x (n+1) := by
      exact add_pos (by linarith) (div_pos r q)
    have h : ((n:ℝ)+1) / (x + moment x (n+2)/moment x (n+1)) =
        moment x (n+1)/moment x n := by
      field_simp
      nlinarith [recurrence hx n]
    rw [NormalTails.frac,h,ih]

theorem translate (x : ℝ) :
    (∫ t in Ioi x, pdf t) = pdf x * moment x 0 := by
  unfold moment
  rw [← integral_const_mul, ← integral_indicator measurableSet_Ioi,
    ← integral_indicator measurableSet_Ioi, ← integral_add_right_eq_self _ x]
  apply integral_congr_ae
  filter_upwards with t
  by_cases h : 0 < t
  · have k : t+x ∈ Ioi x := by apply mem_Ioi.mpr; linarith
    rw [indicator_of_mem k, indicator_of_mem (mem_Ioi.mpr h)]
    simp only [pdf,kernel,pow_zero,one_mul]
    rw [show -((t+x)^2)/2 = -(x^2)/2 + (-x*t-t^2/2) by ring, Real.exp_add]
    ring
  · have k : t+x ∉ Ioi x := by simp [h]
    rw [indicator_of_notMem k, indicator_of_notMem (show t ∉ Ioi (0:ℝ) from h)]

/-- The actual one-sided Gaussian probability, before rounding. -/
theorem absolute_error {x : ℝ} (hx : 2 ≤ x) :
    |(∫ t in Ioi x, pdf t) - pdf x * NormalTails.frac x 112 0| ≤
      pdf x * (12 / 10^18) := by
  have hp : 0 ≤ pdf x := by unfold pdf; positivity
  rw [translate, ← mul_sub, abs_mul, abs_of_nonneg hp]
  apply mul_le_mul_of_nonneg_left _ hp
  rw [← exact_fraction hx 112]
  exact NormalTails.depth hx (div_pos (pos hx _) (pos hx _)).le

end
end NormalIntegral
