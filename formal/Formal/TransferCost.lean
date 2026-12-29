import Formal.FluxFit

/-! Descriptive decomposition for the frozen 51y diagnostic. The loss ratio
is averaged after station-specific normalization by a fixed reference.
No value of a new fitted coefficient is needed in this argument. -/

namespace TransferCost
open Finset
noncomputable section

def change (l q t : ℝ) := t*l + t^2*q

variable {I : Type*} [Fintype I]

theorem aggregate (w l q : I → ℝ) (t : ℝ) :
    ∑ i, w i * change (l i) (q i) t =
      change (∑ i, w i * l i) (∑ i, w i * q i) t := by
  unfold change
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem at_one (l q : ℝ) : change l q 1 = l+q := by
  simp [change]

theorem beyond (l q : ℝ) (hl : 0 ≤ l) (hq : 0 ≤ q) (t : ℝ) (ht : 0 ≤ t) :
    0 ≤ change l q t :=
  add_nonneg (mul_nonneg ht hl) (mul_nonneg (sq_nonneg _) hq)

/-- Distinguish an unfavorable initial direction from a favorable
derivative whose improvement does not survive the full adjustment. -/
theorem overshoot (l q : ℝ) (hl : l < 0) (endLoss : 0 < change l q 1) :
    -l < q ∧ ∃ t : ℝ, 0 < t ∧ t < 1 ∧ change l q t < 0 := by
  have hq : -l < q := by rw [at_one] at endLoss; linarith
  refine ⟨hq, ?_⟩
  by_contra! h
  have pos : 0 ≤ l := FluxFit.outward (by linarith : 0 ≤ q) (by
    intro t h₀ h₁
    rcases h₀.eq_or_lt with rfl|hp
    · simp
    rcases h₁.eq_or_lt with rfl|hn
    · exact endLoss.le
    exact h t hp hn)
  linarith

theorem lower (l q t : ℝ) (hq : 0 < q) (ht : 0 ≤ t) :
    -(max (-l) 0)^2/(4*q) ≤ change l q t := by
  rcases le_total 0 l with h|h
  · rw [max_eq_right (neg_nonpos.mpr h)]
    simpa using beyond l q h hq.le t ht
  · rw [max_eq_left (neg_nonneg.mpr h), div_le_iff₀ (by positivity : 0 < 4*q)]
    unfold change
    nlinarith [sq_nonneg (l+2*q*t)]

theorem gain_ceiling (b l q t : ℝ) (hq : 0 < q) (ht : 0 ≤ t) :
    100*(1 - (b+change l q t)) ≤ 100*(1-b+(max (-l) 0)^2/(4*q)) := by
  have h := lower l q t hq ht
  rw [neg_div] at h
  linarith

/-- A change in loss between periods decomposes by simple subtraction.
A positive individual quadratic allocation need not identify an input's
independent effect. -/
theorem attribution (oldL oldQ newL newQ : I → ℝ) :
    (∑ i, (newL i + newQ i)) - (∑ i, (oldL i + oldQ i)) =
    (∑ i, (newL i - oldL i)) + (∑ i, (newQ i - oldQ i)) := by
  simp only [sum_add_distrib, sum_sub_distrib]
  ring

theorem shared_cost_can_be_negative :
    let x : ℝ := 1
    let y : ℝ := -2
    x*(x+y) < 0 ∧ 0 < (x+y)^2 ∧ x*(x+y)+y*(x+y)=(x+y)^2 := by
  norm_num

end
end TransferCost
