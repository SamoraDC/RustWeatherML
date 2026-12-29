import Formal.Flux
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Bounds that can be evaluated before the verifying observation. A sensitivity
statement is conditional on the prerequisites. It is not a weather guarantee. -/
namespace FluxStability
open Flux Finset
noncomputable section

variable {n : ℕ}

theorem rank_error (hn : 0 < n) (d e : ℕ → ℝ) {u ε : ℝ}
    (hu : 0 ≤ u) (hv : u ≤ 1) (proximity : ∀ j ∈ range n, |d j - e j| ≤ ε) :
    |cdf n d u - cdf n e u| ≤ ε*u := by
  unfold cdf
  rw [← sum_sub_distrib]
  calc
    _ ≤ ∑ j ∈ range n, |d j * used n j u - e j * used n j u| :=
      abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ range n, ε * used n j u := by
      refine sum_le_sum fun j hj => ?_
      have pos : 0 ≤ used n j u := by
        unfold used piece
        refine sub_nonneg.mpr (min_le_min le_rfl ?_)
        unfold cut
        apply div_le_div_of_nonneg_right _ (by positivity)
        exact Nat.cast_le.mpr (Nat.le_succ j)
      rw [← sub_mul, abs_mul,abs_of_nonneg pos]
      exact mul_le_mul_of_nonneg_right (proximity j hj) pos
    _ = _ := by rw [← mul_sum, accumulated hn hu hv]

theorem feature_error {K : Type*} [Fintype K] (a : K → ℕ → ℝ)
    (x y b : K → ℝ) (j : ℕ) (row : ∀ k, |a k j| ≤ b k) :
    |ratio a x j - ratio a y j| ≤ ∑ k, |x k - y k| * b k := by
  unfold ratio
  rw [add_sub_add_left_eq_sub, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans <| sum_le_sum fun k _ => ?_
  rw [← sub_mul, abs_mul]
  exact mul_le_mul_of_nonneg_left (row k) (abs_nonneg _)

theorem reverse_error (hn : 0 < n) (d : ℕ → ℝ)
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {u v ε : ℝ} (hu : 0 ≤ u) (pu : u ≤ 1) (hv : 0 ≤ v) (pv : v ≤ 1)
    (proximity : |cdf n d v - cdf n d u| ≤ ε) :
    |v-u| ≤ 10*ε := by
  rw [abs_le] at proximity ⊢
  rcases le_total u v with h | h
  · constructor <;> linarith [(slope hn d safe hu h pv).1]
  · constructor <;> linarith [(slope hn d safe hv h pu).1]

/-- Every quantile has a minimum possible rank distance from each endpoint. -/
theorem tail_guard (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n:ℝ))
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {u p : ℝ} (hu : 0 ≤ u) (pu : u ≤ 1) (q : cdf n d u = p) :
    10*p/19 ≤ u ∧ u ≤ 10*p ∧ 10*(1-p)/19 ≤ 1-u ∧ 1-u ≤ 10*(1-p) := by
  obtain ⟨zero,one⟩ := endpoints hn d mass
  obtain ⟨a,b⟩ := slope hn d safe le_rfl hu pu
  obtain ⟨c,e⟩ := slope hn d safe hu pu le_rfl
  refine ⟨?_,?_,?_,?_⟩ <;> linarith

/-- The median of the learned distribution can only move within this range,
given the initial forecast m and the logistic scale a, in degrees. -/
theorem median_degrees (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n:ℝ))
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {u m a : ℝ} (hu : 0 ≤ u) (pu : u ≤ 1) (med : cdf n d u = 1/2)
    (scale : 0 ≤ a) :
    |(m + a*Real.log (u/(1-u))) - m| ≤ a*Real.log (14/5) := by
  obtain ⟨lo,hi⟩ := median_limit hn d mass safe hu pu med
  have left : 0 < u := by linarith
  have right : 0 < 1-u := by linarith
  have a1 : (14/5:ℝ)⁻¹ ≤ u/(1-u) := by
    apply (le_div_iff₀ right).2
    norm_num
    linarith
  have a2 : u/(1-u) ≤ (14/5:ℝ) := by
    apply (div_le_iff₀ right).2
    linarith
  have b1 := (Real.log_le_log_iff (by positivity) (by positivity)).2 a1
  have b2 := (Real.log_le_log_iff (by positivity) (by positivity)).2 a2
  rw [Real.log_inv] at b1
  rw [add_sub_cancel_left, abs_mul, abs_of_nonneg scale]
  exact mul_le_mul_of_nonneg_left (abs_le.mpr ⟨b1,b2⟩) scale

/-- If even this post-event lower bound exceeds the error of a competitor,
no alternative trained profiles from the same family could win on that case. -/
theorem unavoidable {m p y b : ℝ} (band : |p-m| ≤ b) :
    max 0 (|y-m|-b) ≤ |y-p| := by
  refine max_le (abs_nonneg _) ?_
  linarith [abs_sub_le y p m]

end
end FluxStability
