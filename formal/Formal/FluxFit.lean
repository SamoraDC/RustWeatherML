import Formal.FluxStability
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.Real.Sqrt

/-! Stability under unfinished optimization. Everything here concerns a
single finite training objective, in real arithmetic. In particular these
theorems never assume any probabilistic relation to a future observation.
The basis can be approximate. The congruence and rotation of the rows must
be computed for that same basis. -/

namespace FluxFit
open Finset
noncomputable section

/-- A minimum on a segment implies a nonnegative outgoing derivative
for a quadratic. The step is chosen inside the feasible segment. -/
theorem outward {d q : ℝ} (hq : 0 ≤ q)
    (opt : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ t*d + t^2*q) : 0 ≤ d := by
  by_contra! neg
  by_cases h : 0 ≤ d+2*q
  · have pos : 0 < 2*q := by linarith
    let t := -d/(2*q)
    have ht : 0 < t := div_pos (by linarith) pos
    have one : t ≤ 1 := (div_le_iff₀ pos).2 (by linarith)
    have htq : t*(2*q) = -d := div_mul_cancel₀ _ pos.ne'
    have htd := mul_pos_of_neg_of_neg (neg_lt_zero.mpr ht) neg
    nlinarith [opt t ht.le one, congrArg (fun u => t*u) htq]
  · have f := opt 1 (by norm_num) (by norm_num)
    simp only [one_mul,one_pow] at f
    linarith only [f, h, hq]

/-- g is the derivative at the current iterate toward the optimum and
q the quadratic cost of that displacement. The FW gap dominates -g. -/
theorem half_gap {g q gap : ℝ} (hq : 0 ≤ q) (oracle : -g ≤ gap)
    (opt : ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      g + q ≤ (1-t)*g + (1-t)^2*q) :
    q ≤ gap/2 := by
  have h : 0 ≤ -g-2*q := outward hq (by
    intro t lo hi
    nlinarith [opt t lo hi])
  linarith

/-- Displacements of cumulative mass have zero outer anchors.
One contribution to the ridge is a Dirichlet energy. -/
theorem ridge (J r x y : ℝ) (positive : J ≠ 0) :
    (r/J)*(J*(x-y))^2 = r*J*(x-y)^2 := by
  field_simp

/-- For a PSD form, use the energies of the sum and the difference of
the two rows to bound the mixed entry, including either sign of c. -/
theorem mixed {e f b : ℝ} (plus : 0 ≤ e+f+2*b) (minus : 0 ≤ e+f-2*b)
    (c : ℝ) : -( |c| * (e+f)) ≤ 2*c*b := by
  rcases le_total 0 c with h|h
  · rw [abs_of_nonneg h]
    nlinarith [mul_nonneg h plus]
  · rw [abs_of_nonpos h]
    nlinarith [mul_nonpos_of_nonpos_of_nonneg h minus]

variable {I : Type*} [Fintype I]

/-- Diagonal minorant for arbitrary row energies. c has the off-diagonal
entries of either rotated symmetric matrix (zero on the diagonal).
Apply twice, to H and the difference form L. -/
theorem row_bound (d e : I → ℝ) (c b : I → I → ℝ)
    (sym : ∀ i j, c i j = c j i)
    (plus : ∀ i j, 0 ≤ e i+e j+2*b i j)
    (minus : ∀ i j, 0 ≤ e i+e j-2*b i j) :
    ∑ i, (d i - ∑ j, |c i j|) * e i ≤
      (∑ i, d i * e i) + ∑ i, ∑ j, c i j * b i j := by
  have term (i j : I) : -(|c i j| * e i) - |c i j| * e j ≤ 2*(c i j*b i j) := by
    linarith [mixed (plus i j) (minus i j) (c i j)]
  have all := sum_le_sum (s := univ) (fun i _ =>
    sum_le_sum (s := univ) (fun j _ => term i j))
  have flip : (∑ i, ∑ j, |c i j| * e j) = ∑ i, ∑ j, |c i j| * e i := by
    rw [sum_comm]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    rw [sym j i]
  simp only [sum_sub_distrib, sum_neg_distrib, ← mul_sum] at all
  rw [flip] at all
  simp only [sub_mul, sum_sub_distrib, sum_mul]
  linarith

/-- Recursive elimination of a tridiagonal arm. Each new node has
diagonal d, edge e connecting it to its parent, and coordinate y.
The information passed to the parent is lower curvature loss a. -/
inductive Arm : (ℝ → ℝ) → ℝ → Prop where
  | nil : Arm (fun _ => 0) 0
  | step {cost : ℝ → ℝ} {a : ℝ} (d e y : ℝ) (prior : Arm cost a)
      (pivot : 0 < d-a) :
      Arm (fun x => cost y + d*y^2 + 2*e*y*x) (e^2/(d-a))

theorem eliminate {cost : ℝ → ℝ} {a : ℝ} (arm : Arm cost a) (x : ℝ) :
    -(a*x^2) ≤ cost x := by
  induction arm generalizing x with
  | nil => simp
  | @step cost a d e y prior pivot ih =>
    have lower : -(e^2/(d-a)*x^2) ≤ (d-a)*y^2 + 2*e*y*x := by
      field_simp
      nlinarith [sq_nonneg ((d-a)*y+e*x)]
    dsimp
    linarith [ih y]

theorem diagonal {left right : ℝ → ℝ} {a b d : ℝ} (x : ℝ)
    (hl : Arm left a) (hr : Arm right b) (pivot : 0 < d-a-b) :
    x^2 ≤ (1/(d-a-b)) * (left x + d*x^2 + right x) := by
  rw [one_div, inv_mul_eq_div, le_div_iff₀ pivot]
  linarith [eliminate hl x, eliminate hr x]

/-- A row bound together with a total curvature bound yields the
pointwise probability radius at a given internal boundary. -/
theorem radius (u z v cost : I → ℝ) {gap : ℝ}
    (nonneg : ∀ i, 0 ≤ cost i) (pos : ∀ i, 0 < v i)
    (total : ∑ i, cost i ≤ gap/2)
    (each : ∀ i, z i ^ 2 ≤ v i * cost i) :
    |∑ i, u i * z i| ≤ Real.sqrt ((gap/2) * ∑ i, u i^2*v i) := by
  have vp (i : I) : 0 ≤ u i^2*v i := mul_nonneg (sq_nonneg _) (pos i).le
  have prod (i : I) : (u i*z i)^2 ≤ cost i * (u i^2*v i) := by
    nlinarith [mul_le_mul_of_nonneg_left (each i) (sq_nonneg (u i))]
  apply Real.le_sqrt_of_sq_le
  rw [sq_abs]
  have cs := sum_sq_le_sum_mul_sum_of_sq_le_mul univ
    (fun i _ => nonneg i) (fun i _ => vp i) (fun i _ => prod i)
  exact cs.trans (mul_le_mul_of_nonneg_right total (sum_nonneg (fun i _ => vp i)))

/-- A zero gap rules out optimization-induced movement even at a point
never used for training. This does not identify the true data law. -/
theorem zero {movement leverage : ℝ}
    (radiusBound : |movement| ≤ Real.sqrt (((0:ℝ)/2) * leverage)) :
    movement = 0 := by
  simpa using radiusBound

/-- Forward and backward propagation can tighten a node without losing
the optimizing CDF. The two increments are bounded on a single cell. -/
theorem forward {x y l h a b : ℝ} (box : l ≤ x ∧ x ≤ h)
    (rise : a ≤ y-x ∧ y-x ≤ b) : l+a ≤ y ∧ y ≤ h+b := by
  constructor <;> linarith

theorem backward {x y l h a b : ℝ} (box : l ≤ y ∧ y ≤ h)
    (rise : a ≤ y-x ∧ y-x ≤ b) : l-b ≤ x ∧ x ≤ h-a := by
  constructor <;> linarith

theorem interpolate {l x y r t : ℝ} (a : l ≤ x) (b : r ≤ y) (ht : 0 ≤ t ∧ t ≤ 1) :
    (1-t)*l+t*r ≤ (1-t)*x+t*y :=
  add_le_add (mul_le_mul_of_nonneg_left a (by linarith)) (mul_le_mul_of_nonneg_left b ht.1)

theorem invert {l f h : ℝ → ℝ} {x y z p : ℝ} (mono : StrictMono f)
    (lo : ∀ u, l u ≤ f u) (hi : ∀ u, f u ≤ h u)
    (atx : h x = p) (aty : f y = p) (atz : l z = p) :
    x ≤ y ∧ y ≤ z := by
  constructor
  · apply mono.le_iff_le.mp
    exact (hi x).trans_eq (atx.trans aty.symm)
  · apply mono.le_iff_le.mp
    exact (aty.trans atz.symm).le.trans (lo z)

end
end FluxFit
