import Formal.Flux
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Stable interval probabilities and a prospective cancellation diagnostic.
The only assumption on rounding is the explicit nearest-neighbour property.
There is no assertion that a hardware approximation is correctly rounded. -/
namespace FluxTail
open Finset Flux
noncomputable section

def base (x : ℝ) := Real.exp x / (1 + Real.exp x)

theorem positive (x : ℝ) : 0 < base x := by unfold base; positivity

theorem reflection (x : ℝ) : base (-x) = 1 - base x := by
  unfold base
  rw [Real.exp_neg]
  field_simp
  ring

theorem below (x : ℝ) : base x < 1 := by
  have h := positive (-x)
  rw [reflection] at h
  linarith

theorem increment (l h : ℝ) :
    base h - base l = base h * base (-l) * (1 - Real.exp (l - h)) := by
  rw [reflection, Real.exp_sub]
  unfold base
  field_simp
  ring

theorem increasing {l h : ℝ} (lt : l < h) : base l < base h := by
  apply sub_pos.mp
  rw [increment]
  apply mul_pos (mul_pos (positive h) (positive _))
  apply sub_pos.mpr
  simpa using Real.exp_lt_exp.mpr (sub_neg.mpr lt : l - h < 0)

def mirror (r : ℝ → ℝ) (u : ℝ) := 1 - r (1-u)

theorem survival_by_reflection (r : ℝ → ℝ) (x : ℝ) :
    mirror r (base (-x)) = 1 - r (base x) := by
  unfold mirror
  rw [reflection, sub_sub_cancel]

theorem upper_quantile (r : ℝ → ℝ) {p y : ℝ} (h : mirror r (base y) = p) :
    1 - r (base (-y)) = p := by
  rw [← survival_by_reflection, neg_neg, h]

variable {n : ℕ}

/-- No allowed weather case can have zero mass on a nonempty interval,
including intervals spanning more than one cell. -/
theorem interval (hn : 0 < n) (d : ℕ → ℝ)
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {l h : ℝ} (lt : l < h) :
    let p := base h * base (-l) * (1 - Real.exp (l-h))
    let q := cdf n d (base h) - cdf n d (base l)
    0 < q ∧ p/10 ≤ q ∧ q ≤ 19*p/10 := by
  dsimp only
  rw [← increment]
  exact ⟨sub_pos.mpr (Flux.strict hn d safe (positive l).le (increasing lt) (below h).le),
    Flux.slope hn d safe (positive l).le (increasing lt).le (below h).le⟩

theorem survival (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n:ℝ))
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10) (x : ℝ) :
    0 < 1 - cdf n d (base x) ∧
    1 - cdf n d (base x) ≤ 19 * Real.exp (-x) / 10 := by
  have lo := positive x
  have hi := below x
  have s := Flux.slope hn d safe lo.le hi.le le_rfl
  rw [(endpoints hn d mass).2] at s
  have cap : base (-x) ≤ Real.exp (-x) := by
    unfold base
    apply div_le_self (Real.exp_pos _).le
    linarith [Real.exp_pos (-x)]
  rw [reflection] at cap
  constructor <;> linarith [s.1,s.2]

/-- For a gap g to the predecessor of one, the rank may have no room
for a representable positive survival when computed by subtraction.
The condition is sufficient for *every* admitted set of slopes. -/
theorem cdf_rounds_to_one (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n:ℝ))
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {x g r : ℝ} (far : Real.exp (-x) < 5*g/19)
    (lattice : r = 1 ∨ r ≤ 1-g)
    (nearest : |cdf n d (base x) - r| ≤ |cdf n d (base x) - 1|) :
    1 - r = 0 ∧ 0 < 1 - cdf n d (base x) := by
  have h := survival hn d mass safe x
  refine ⟨?_, h.1⟩
  rcases lattice with e | e
  · rw [e, sub_self]
  · rw [abs_of_neg (show cdf n d (base x) - 1 < 0 by linarith [h.1])] at nearest
    have t := le_trans (le_abs_self _) nearest
    linarith [h.2]

/-- If a rank uncertainty affects only the location inside a pair of
adjacent cells, the error is bounded by the slope jump times the distance. -/
theorem split_error {a b t r m : ℝ}
    (ha : 1/10 ≤ a ∧ a ≤ 19/10) (hb : 1/10 ≤ b ∧ b ≤ 19/10) :
    |(t*a+(m-t)*b) - (r*a+(m-r)*b)| ≤ (18/10)*|t-r| := by
  rw [show (t*a+(m-t)*b) - (r*a+(m-r)*b) = (a-b)*(t-r) by ring, abs_mul]
  exact mul_le_mul_of_nonneg_right (abs_le.mpr ⟨by linarith [ha.1,hb.2],
    by linarith [ha.2,hb.1]⟩) (abs_nonneg _)

theorem scaled_split (a b m t s : ℝ) (hs : s ≠ 0) :
    ((s*t)*a+(s*m-s*t)*b)/s = t*a+(m-t)*b := by field_simp

/-- In the outer logistic tail, dropping the denominator gives relative
error exp(x). This identity quantifies the discarded term in real numbers. -/
theorem remote (x c : ℝ) :
    Real.exp (x/2) * (Real.exp (x/2)*c) - base x*c =
       Real.exp x * (base x*c) := by
  rw [← mul_assoc, ← Real.exp_add, show x/2+x/2=x by ring]
  unfold base
  field_simp
  ring

end
end FluxTail
