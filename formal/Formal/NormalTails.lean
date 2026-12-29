import Mathlib.Tactic

/-!
Why subtracting two terms of size 1/2 is risky in a tail. A finite
Laplace fraction, its continuants, the error for any nonnegative
remainder and the exact depth used in the new training routine.
These are statements over real numbers. NormalIntegral supplies
the nonnegative remainder for the Gaussian integral. The floating
point calculation is independently checked against erfc on a grid.
-/
namespace NormalTails
noncomputable section

/-- For a normal loss, membership in [0,1] is equivalent to the bound
on its mean gradient. In particular, clipping the optimizer's *whole*
update later is not a substitute for a valid CDF. -/
theorem gradient (p : ℝ) : |1-2*p| ≤ 1 ↔ 0 ≤ p ∧ p ≤ 1 := by
  rw [abs_le]
  constructor <;> intro h <;> constructor <;> linarith

theorem cancellation {q ε : ℝ} (h : q < ε) :
    1/2 - ((1/2 - q)+ε) < 0 ∧ 1 < |1-2*(1/2-((1/2-q)+ε))| := by
  have neg : 1/2 - ((1/2 - q)+ε) < 0 := by linarith
  exact ⟨neg, lt_of_not_ge (fun b => neg.not_ge ((gradient _).mp b).1)⟩

/-- The expression recursively inserts the omitted term t, starting from
the deepest denominator. The Rust loop uses n = 112 and t = 0. -/
def frac (x : ℝ) : ℕ → ℝ → ℝ
  | 0, t => 1/(x+t)
  | n+1, t => frac x n (((n:ℝ)+1)/(x+t))

theorem probability {x φ : ℝ} (hx : 2 ≤ x) (hφ : 0 ≤ φ ∧ φ ≤ 1)
    (n : ℕ) (t : ℝ) (ht : 0 ≤ t) :
    0 ≤ φ * frac x n t ∧ φ * frac x n t ≤ 1/2 := by
  induction n generalizing t with
  | zero =>
    rw [frac, ← mul_div_assoc, mul_one]
    have pos : 0 < x+t := by linarith
    exact ⟨div_nonneg hφ.1 pos.le, (div_le_iff₀ pos).mpr (by linarith)⟩
  | succ n ih =>
    rw [frac]
    exact ih _ (div_nonneg (by positivity) (by linarith))

def cont (x a b : ℝ) : ℕ → ℝ × ℝ
  | 0 => (a,b)
  | n+1 =>
    let p := cont x a b n
    (p.2, x*p.2+((n:ℝ)+1)*p.1)

def lower : ℕ → ℕ × ℕ
  | 0 => (1,2)
  | n+1 =>
    let p := lower n
    (p.2,2*p.2+(n+1)*p.1)

theorem lower_pos (n : ℕ) : 0 < (lower n).1 ∧ 0 < (lower n).2 := by
  induction n with
  | zero => norm_num [lower]
  | succ n ih =>
    simp only [lower]
    exact ⟨ih.2,by have := ih.2; positivity⟩

theorem dominates {x : ℝ} (hx : 2 ≤ x) (n : ℕ) :
    (lower n).1 ≤ (cont x 1 x n).1 ∧ (lower n).2 ≤ (cont x 1 x n).2 := by
  induction n with
  | zero => simpa [lower,cont] using hx
  | succ n ih =>
    simp only [lower,cont]
    push_cast
    exact ⟨ih.2,add_le_add (mul_le_mul hx ih.2 (by positivity) (by linarith))
      (mul_le_mul_of_nonneg_left ih.1 (by positivity))⟩

theorem positive {x : ℝ} (hx : 2 ≤ x) (n : ℕ) :
    0 < (cont x 1 x n).1 ∧ 0 < (cont x 1 x n).2 := by
  have h := dominates hx n
  have p := lower_pos n
  exact ⟨lt_of_lt_of_le (by exact_mod_cast p.1) h.1,
         lt_of_lt_of_le (by exact_mod_cast p.2) h.2⟩

theorem formula {x : ℝ} (hx : 2 ≤ x) (n : ℕ) (t : ℝ) (ht : 0 ≤ t) :
    frac x n t =
      ((cont x 0 1 n).2+t*(cont x 0 1 n).1) /
      ((cont x 1 x n).2+t*(cont x 1 x n).1) := by
  induction n generalizing t with
  | zero => simp [frac,cont]
  | succ n ih =>
    have pos : 0 < x+t := by linarith
    rw [frac,ih _ (by positivity)]
    simp only [cont]
    have pp := positive hx n
    have h₁ : 0 < (cont x 1 x n).1 := pp.1
    have h₂ : 0 < (cont x 1 x n).2 := pp.2
    have xx : 0 < x := by linarith
    field_simp
    ring

theorem determinant (x : ℝ) (n : ℕ) :
    |(cont x 0 1 n).2*(cont x 1 x n).1 - (cont x 0 1 n).1*(cont x 1 x n).2| =
      (n.factorial : ℝ) := by
  induction n with
  | zero => simp [cont]
  | succ n ih =>
    simp only [cont,Nat.factorial_succ]
    push_cast
    rw [← ih]
    have scale : ∀ v : ℝ, ((n:ℝ)+1) * |v| = |((n:ℝ)+1)*v| := by
      intro v
      rw [abs_mul, abs_of_nonneg (show (0:ℝ) ≤ n+1 by positivity)]
    rw [scale]
    apply abs_eq_abs.mpr
    right
    ring

theorem contrast {a b c d t : ℝ} (hc : 0 < c) (hd : 0 < d) (ht : 0 ≤ t) :
    |(b+t*a)/(d+t*c) - b/d| ≤ |b*c-a*d|/(c*d) := by
  have u : 0 < d+t*c := by positivity
  have diff : (b+t*a)/(d+t*c)-b/d = (-(b*c-a*d)*t)/((d+t*c)*d) := by
    field_simp
    ring
  rw [diff, abs_div, abs_mul, abs_neg, abs_of_nonneg ht, abs_of_pos (mul_pos u hd)]
  apply (div_le_div_iff₀ (mul_pos u hd) (mul_pos hc hd)).mpr
  nlinarith [mul_nonneg (abs_nonneg (b*c-a*d)) (sq_nonneg d)]

theorem truncation {x : ℝ} (hx : 2 ≤ x) (n : ℕ) (t : ℝ) (ht : 0 ≤ t) :
    |frac x n t - frac x n 0| ≤ (n.factorial : ℝ) /
      ((lower n).1 * ((lower n).2 : ℝ)) := by
  rw [formula hx n _ ht, formula hx n 0 le_rfl, zero_mul, zero_mul,add_zero,add_zero]
  have p := positive hx n
  have lo := lower_pos n
  have a := dominates hx n
  refine (contrast p.1 p.2 ht).trans ?_
  rw [determinant]
  have h₁ : (0:ℝ) < (lower n).1 := by exact_mod_cast lo.1
  have h₂ : (0:ℝ) < (lower n).2 := by exact_mod_cast lo.2
  exact div_le_div_of_nonneg_left (by positivity) (by positivity)
    (mul_le_mul a.1 a.2 h₂.le p.1.le)

private theorem depth_nat :
    (112 : ℕ).factorial * 10^18 ≤ 12 * ((lower 112).1 * (lower 112).2) := by decide +kernel

/-- Upper bound 1.2e-17 for every nonnegative remainder. No empirical
constant is imported as an axiom. Floating point errors are additional. -/
theorem depth {x t : ℝ} (hx : 2 ≤ x) (ht : 0 ≤ t) :
    |frac x 112 t - frac x 112 0| ≤ 12 / 10^18 := by
  refine (truncation hx 112 t ht).trans ?_
  have lo := lower_pos 112
  have pos : (0:ℝ) < (lower 112).1 * ((lower 112).2 : ℝ) := by
    exact_mod_cast Nat.mul_pos lo.1 lo.2
  rw [div_le_div_iff₀ pos (by norm_num : (0:ℝ)<10^18)]
  exact_mod_cast depth_nat

end
end NormalTails
