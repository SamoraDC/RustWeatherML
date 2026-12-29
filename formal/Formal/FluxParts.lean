import Formal.Flux
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
Accounting identities for a fixed law. Quantile effects use average
relative density changes on either side of the fitted rank. CRPS effects
split pair interactions in equal halves. Neither is a causal intervention.
-/

namespace FluxParts
open Finset
noncomputable section

def rate (x : ℝ) : ℝ := if x = 0 then 1 else Real.log (1+x) / x

theorem rate_at_zero : rate 0 = 1 := by simp [rate]

theorem rate_product (x : ℝ) : x * rate x = Real.log (1+x) := by
  by_cases h : x = 0
  · simp [h]
  · rw [rate, ite_eq_right h]
    field_simp

theorem rate_positive {x : ℝ} (h : 0 < 1+x) : 0 < rate x := by
  rcases lt_trichotomy x 0 with l|e|g
  · rw [rate, ite_eq_right l.ne]
    exact div_pos_of_neg_of_neg (Real.log_neg h (by linarith)) l
  · rw [e, rate_at_zero]
    norm_num
  · rw [rate, ite_eq_right g.ne']
    exact div_pos (Real.log_pos (by linarith)) g

def loc (m a p : ℝ) := m + a * (Real.log p - Real.log (1-p))

theorem transfer {p v L T : ℝ} (left : p = v * (1+L)) (right : 1-p = (1-v)*(1+T))
    (hv : 0 < v) (hv' : v < 1) (hl : 0 < 1+L) (ht : 0 < 1+T) (m a : ℝ) :
    loc m a v - loc m a p = a * (Real.log (1+T) - Real.log (1+L)) := by
  have below : Real.log p = Real.log v + Real.log (1+L) := by
    rw [left, Real.log_mul hv.ne' hl.ne']
  have above : Real.log (1-p) = Real.log (1-v) + Real.log (1+T) := by
    rw [right, Real.log_mul (sub_pos.mpr hv').ne' ht.ne']
  unfold loc
  rw [above,below]
  ring

variable {I : Type*} [Fintype I]

theorem ranks (d : I → ℝ) {v p : ℝ} (hv : 0 < v) (hv' : v < 1)
    (hp : p = v + ∑ i, d i) :
    p = v * (1 + ∑ i, d i / v) ∧
    1-p = (1-v) * (1 + ∑ i, -d i / (1-v)) := by
  have hn : 0 < 1-v := sub_pos.mpr hv'
  simp only [div_eq_mul_inv, ← sum_mul, sum_neg_distrib]
  rw [hp]
  constructor <;> field_simp
  ring

theorem quantile_closes (l r : I → ℝ) {p v : ℝ}
    (hv : 0 < v) (hv' : v < 1)
    (hl : 0 < 1 + ∑ i, l i) (ht : 0 < 1 + ∑ i, r i)
    (left : p = v * (1 + ∑ i, l i))
    (right : 1-p = (1-v) * (1 + ∑ i, r i)) (m a : ℝ) :
    (∑ i, a * (r i * rate (∑ j, r j) - l i * rate (∑ j, l j))) =
      loc m a v - loc m a p := by
  rw [← mul_sum, sum_sub_distrib, ← sum_mul, ← sum_mul, rate_product, rate_product]
  exact (transfer left right hv hv' hl ht m a).symm

theorem sign {d v a L T : ℝ} (hd : 0 < d) (hv : 0 < v) (hv' : v < 1) (ha : 0 < a)
    (hl : 0 < 1+L) (ht : 0 < 1+T) :
    a * ((-d/(1-v))*rate T - (d/v)*rate L) < 0 := by
  have first := mul_neg_of_neg_of_pos
    (div_neg_of_neg_of_pos (neg_neg_of_pos hd) (sub_pos.mpr hv')) (rate_positive ht)
  have second := mul_pos (div_pos hd hv) (rate_positive hl)
  exact mul_neg_of_pos_of_neg ha (by linarith)

/-- A quadratic set loss has a linear term and a symmetric matrix of
interactions. Each feature receives its linear term and the row sum. -/
theorem score_closes (a c : ℝ) (u : I → ℝ) (h : I → I → ℝ) :
    (∑ i, a * (2*u i + ∑ j, h i j)) =
      (c + a * (2*∑ i, u i + ∑ i, ∑ j, h i j)) - c := by
  rw [← mul_sum, sum_add_distrib, ← mul_sum]
  ring

/-- Forward and reverse orders include each distinct partner exactly once.
Here before and after are the respective sums over the two sets.
The diagonal term is present in either marginal contribution. -/
theorem two_orders (a u self before after : ℝ) :
    (a*(2*u+self+2*before) + a*(2*u+self+2*after))/2 =
      a * (2*u+(self+before+after)) := by ring

/-- Fit a bilinear interaction exactly using two end-point marginals.
h is the self interaction of the feature, r that of all remaining ones,
and k is the cross-product before multiplying by two. -/
theorem endpoints (c u w h k r : ℝ) :
    (((c+2*u+h) - c) + ((c+2*(u+w)+h+2*k+r) - (c+2*w+r)))/2 =
       2*u + (h+k) := by ring

/-- Linear terms can cancel despite nonzero attributed amounts. -/
theorem cancellation (x : ℝ) : x + (-x) = 0 := add_neg_cancel x

/-- Two identical predictors can carry unequal coefficients while
producing the same forecast. Attribution depends on the representation. -/
theorem not_identified :
    (∀ x : ℝ, x*(1/4) + x*0 = x*0 + x*(1/4)) ∧
    (1:ℝ)*(1/4) ≠ 1*0 := by
  constructor
  · intro x
    ring
  · norm_num

end
end FluxParts
