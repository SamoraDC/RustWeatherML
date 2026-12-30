import Formal.FluxOracle
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
Algebra of the rank-domain integrals, the compressed CRPS objective and
the conditional training certificate. The proofs use exact real numbers.
-/
namespace FluxRisk
open Finset
noncomputable section

def affine (a b u : ℝ) := a + (b-a)*u
def primitive (a b c d u : ℝ) := a*c*Real.log u - b*d*Real.log (1-u) - (b-a)*(d-c)*u

/-- The three terms evaluated by Line::inner, on an open probability interval. -/
theorem integral_piece {u : ℝ} (lo : 0 < u) (hi : u < 1) (a b c d : ℝ) :
    HasDerivAt (primitive a b c d)
      (affine a b u * affine c d u / (u*(1-u))) u := by
  have rest : 1-u ≠ 0 := by linarith
  have t : HasDerivAt (fun v : ℝ => 1-v) (-1) u := by
    simpa using (hasDerivAt_id' u).const_sub 1
  have h := ((Real.hasDerivAt_log lo.ne').const_mul (a*c)).sub ((t.log rest).const_mul (b*d))
  unfold primitive
  convert h.sub ((hasDerivAt_id' u).const_mul ((b-a)*(d-c))) using 1
  unfold affine
  field_simp
  ring

theorem left_tail (b d u : ℝ) :
    primitive 0 b 0 d u = -b*d*Real.log (1-u) - b*d*u := by
  unfold primitive
  ring

theorem right_tail (a c u : ℝ) :
    primitive a 0 c 0 u = a*c*Real.log u - a*c*u := by
  unfold primitive
  ring

/-- The outcome step is fixed at the *common* verification value. -/
theorem expansion (u step flux : ℝ) :
    (u+flux-step)^2 = (u-step)^2 + 2*(u-step)*flux + flux^2 := by ring

theorem support (current competitor step : ℝ) :
    (current-step)^2 + 2*(current-step)*(competitor-current) ≤ (competitor-step)^2 := by
  nlinarith [sq_nonneg (competitor-current)]

/-- No finite-rank approximation to the expectation was needed for this
inequality. At a threshold the outcome step is Bernoulli with probability p. -/
theorem expected_gain (pred competitor p : ℝ) :
    p*((pred-1)^2 - (competitor-1)^2) + (1-p)*(pred^2-competitor^2) =
    (pred-p)^2 - (competitor-p)^2 := by ring

variable {I K J : Type*} [Fintype I] [Fintype K] [Fintype J]
def moment (w : I → ℝ) (x : I → K → ℝ) (g : I → J → ℝ) (k : K) (j : J) :=
  ∑ i, w i * x i k * g i j

def gram (w : I → ℝ) (x : I → K → ℝ) (k l : K) := ∑ i, w i * x i k * x i l

/-- The training stream can be discarded once its linear moments are saved. -/
theorem compress_linear (w : I → ℝ) (x : I → K → ℝ) (g : I → J → ℝ) (a : K → J → ℝ) :
    (∑ i, w i * (∑ k, ∑ j, x i k * g i j * a k j)) =
    ∑ k, ∑ j, moment w x g k j * a k j := by
  simp only [moment, mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]
  refine sum_congr rfl fun _ _ => ?_
  rw [sum_comm]

/-- All cross terms of the quadratic part use the same K by K matrix.
Here r is the bilinear form between two rows of the cumulative profiles. -/
theorem compress_quadratic (w : I → ℝ) (x : I → K → ℝ) (r : K → K → ℝ) :
    (∑ i, w i * (∑ k, ∑ l, x i k * x i l * r k l)) =
    ∑ k, ∑ l, gram w x k l * r k l := by
  exact compress_linear w x x r

theorem gram_psd (w : I → ℝ) (x : I → K → ℝ) (u : K → ℝ)
    (positive : ∀ i, 0 ≤ w i) :
    0 ≤ ∑ k, ∑ l, gram w x k l * (u k * u l) := by
  rw [← compress_quadratic w x (fun k l => u k * u l)]
  refine sum_nonneg fun i _ => mul_nonneg (positive i) ?_
  have eq : (∑ k, ∑ l, x i k * x i l * (u k * u l)) = (∑ k, x i k * u k)^2 := by
    rw [pow_two, sum_mul]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun _ _ => ?_
    ring
  rw [eq]
  exact sq_nonneg _

/-- A bound on remaining objective error, conditional on floating point errors
in the supporting inequality and in minimization of the linear surrogate. -/
theorem optimization_error (value alternative atCurrent atOther atVertex drift gap : ℝ)
    (linearized : value + (atOther - atCurrent) - drift ≤ alternative)
    (vertex : atVertex ≤ atOther + gap) :
    value - alternative ≤ (atCurrent - atVertex) + drift + gap := by linarith

end
end FluxRisk
