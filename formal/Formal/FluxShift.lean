import Formal.FluxRisk
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.MeanValue

/-! # Detecting sensitivity before observing the target

The baseline minus the corrected score is positive for an improvement.
All distributional statements below are conditional. The theorem about a
radius concerns a norm (use L² of *CDF differences* with physical Lebesgue
measure, not of uncentered CDFs). No radius is estimated here.
-/
namespace FluxShift
open MeasureTheory Set
open scoped Topology
noncomputable section

/-- The mirror in rank is a valid monotone shape whenever the original
map is. Conservation at both endpoints follows by substitution. -/
theorem reflection {a b u v : ℝ} (low : (b-a)/10 ≤ v-u)
    (high : v-u ≤ 19*(b-a)/10) :
    (b-a)/10 ≤ (2*b-v)-(2*a-u) ∧ (2*b-v)-(2*a-u) ≤ 19*(b-a)/10 := by
  constructor <;> linarith

/-- At each threshold the true CDF mixes a corrected law and its mirror.
The coefficient does not depend on the threshold. -/
theorem reversal (x d p : ℝ) :
    let truth := (1-p)*(x+d) + p*(x-d)
    truth * ((x-1)^2 - (x+d-1)^2) + (1-truth)*(x^2 - (x+d)^2) =
      (1-4*p)*d^2 := by
  dsimp
  ring

theorem integrated_reversal (energy : ℝ) (pos : 0 < energy) (p : ℝ) :
    0 < (1-4*p)*energy ↔ p < 1/4 := by
  rw [mul_pos_iff_of_pos_right pos]
  constructor <;> intro h <;> linarith

/-- Use D = corrected minus baseline, H = truth minus corrected.
Triangle inequality suffices. Units of the norm are square root of degrees. -/
theorem arbitrary_shift {V : Type*} [SeminormedAddCommGroup V] (D H : V) (r : ℝ)
    (bound : ‖H‖ ≤ r) :
    ‖D‖^2 - 2*‖D‖*r ≤ ‖D+H‖^2 - ‖H‖^2 := by
  have tri : ‖D‖ ≤ ‖D+H‖ + ‖H‖ := by
    simpa only [add_sub_cancel_right] using norm_sub_le (D+H) H
  have nn : 0 ≤ ‖D+H‖ := norm_nonneg _
  have s : 0 ≤ (‖D+H‖-(‖D‖-‖H‖))*(‖D+H‖+(‖D‖-‖H‖)) := by
    apply mul_nonneg
    · linarith
    · have h : ‖H‖ ≤ ‖D+H‖ + ‖D‖ := by
        simpa only [add_sub_cancel_left] using norm_sub_le (D+H) D
      linarith
  nlinarith [mul_le_mul_of_nonneg_left bound (norm_nonneg D)]

/-- An exact tie at the midpoint, witnessed by a valid mixture of CDFs. -/
theorem midpoint (x d : ℝ) :
    (x-(x+d/2))^2 - (x+d-(x+d/2))^2 = 0 := by ring

/-- The observed verification step changes from 1 to 0 at each temperature
between two increasing possible observations. -/
theorem change (x d : ℝ) :
    x^2-(x+d)^2 - ((x-1)^2-(x+d-1)^2) = -2*d := by ring

/-- Conditional on the cumulative difference d and one score at anchor a,
this integral determines the paired score at every other temperature. -/
def gain (d : ℝ → ℝ) (a k y : ℝ) : ℝ := k - 2 * ∫ t in a..y, d t

theorem slope {d : ℝ → ℝ} (cont : Continuous d) (a k y : ℝ) :
    HasDerivAt (gain d a k) (-2*d y) y := by
  have s := intervalIntegral.integral_hasDerivAt_right
    (cont.intervalIntegrable a y) (cont.stronglyMeasurableAtFilter volume (𝓝 y)) cont.continuousAt
  rw [neg_mul]
  unfold gain
  exact (s.const_mul 2).const_sub k

theorem movement {d : ℝ → ℝ} (cont : Continuous d) (a k l h m : ℝ)
    (order : l ≤ h) (bounded : ∀ y ∈ Icc l h, |d y| ≤ m) :
    |gain d a k h - gain d a k l| ≤ (2*m) * (h-l) := by
  rw [← Real.norm_eq_abs]
  apply norm_image_sub_le_of_norm_deriv_le_segment'
    (f' := fun y => -2*d y) (fun y _ => (slope cont a k y).hasDerivWithinAt) _ h ⟨order,le_rfl⟩
  intro x hx
  rw [Real.norm_eq_abs, abs_mul, abs_neg, abs_of_pos (by norm_num : (0:ℝ)<2)]
  exact mul_le_mul_of_nonneg_left (bounded x ⟨hx.1,hx.2.le⟩) (by norm_num)

/-- The paired score lies between its endpoint values on every piece
of fixed sign, including a flat piece. -/
theorem endpoints {d : ℝ → ℝ} (cont : Continuous d) (a k l h y : ℝ)
    (inside : y ∈ Icc l h)
    (sign : (∀ t ∈ Icc l h, d t ≤ 0) ∨ (∀ t ∈ Icc l h, 0 ≤ d t)) :
    gain d a k y ∈ Icc (min (gain d a k l) (gain d a k h))
      (max (gain d a k l) (gain d a k h)) := by
  have lh := inside.1.trans inside.2
  have L : l ∈ Icc l h := ⟨le_rfl,lh⟩
  have R : h ∈ Icc l h := ⟨lh,le_rfl⟩
  rcases sign with neg | pos
  · have g : MonotoneOn (gain d a k) (Icc l h) :=
      monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc l h)
        (fun x _ => (slope cont a k x).continuousAt.continuousWithinAt)
        (fun x _ => (slope cont a k x).hasDerivWithinAt)
        (fun x hx => by linarith [neg x (interior_subset hx)])
    exact ⟨(min_le_left _ _).trans (g L inside inside.1),
           (g inside R inside.2).trans (le_max_right _ _)⟩
  · have g : AntitoneOn (gain d a k) (Icc l h) :=
      antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc l h)
        (fun x _ => (slope cont a k x).continuousAt.continuousWithinAt)
        (fun x _ => (slope cont a k x).hasDerivWithinAt)
        (fun x hx => by linarith [pos x (interior_subset hx)])
    exact ⟨(min_le_right _ _).trans (g inside R inside.2),
           (g L inside inside.1).trans (le_max_left _ _)⟩

/-- The only interior split to consider on a non-flat linear piece. -/
theorem split_rank (l h t : ℝ) (neq : l ≠ h) :
    (1-t)*l+t*h = 0 ↔ t = l/(l-h) := by
  rw [eq_div_iff (sub_ne_zero.mpr neq)]
  constructor <;> intro v <;> nlinarith

end
end FluxShift
