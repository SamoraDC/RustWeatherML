import Formal.SignalValue

/-!
What is the value of a warning that does not predict the event by itself?
The two-point example has a two degree gap, hence twice Brier loss. We also
give pointwise harm bounds that are decidable before observing the outcome.
-/
namespace SignalRisk
noncomputable section

def risk (p actual : ℝ) := actual * (p-1)^2 + (1-actual)*p^2

/-- At one threshold, the conditional benefit depends only on the distance
to the event probability given all information available at issue time. -/
theorem conditional (old new actual : ℝ) :
    risk old actual - risk new actual = (old-actual)^2-(new-actual)^2 := by
  unfold risk
  ring

theorem calibrated (p new : ℝ) : risk p p ≤ risk new p := by
  have h := conditional p new p
  nlinarith [sq_nonneg (new-p)]

/-- Under equal frequency of opposite directions, a warning alone says
nothing about the event even if the two warning states differ in skill. -/
theorem balanced (p d : ℝ) :
    ((p-d)+(1-(p-d)))/2 = 1/2 ∧ ((p+d)+(1-(p+d)))/2 = 1/2 ∧
      ((p-d)+(p+d))/2 = p := by
  constructor
  · ring
  constructor <;> ring

/-- Half the cases receive a warning and reduce confidence by t.
Forecasts on the other half stay fixed. The target points are 2 degrees apart. -/
theorem value (p d t : ℝ) :
    (2*risk p (p-d) + 2*risk p (p+d))/2 -
      (2*risk (p-t) (p-d) + 2*risk p (p+d))/2 = t*(2*d-t) := by
  unfold risk
  ring

theorem profitable (d t : ℝ) (ht : 0 < t) :
    0 < t*(2*d-t) ↔ t/2 < d := by
  rw [mul_pos_iff_of_pos_left ht]
  constructor <;> intro h <;> linarith

/-- With the same average confidence reduction, acting uniformly pays
the square cost even though the base is calibrated on the two groups combined. -/
theorem constant_cost (p d t : ℝ) :
    (2*risk (p-t/2) (p-d) + 2*risk (p-t/2) (p+d))/2 -
      (2*risk p (p-d) + 2*risk p (p+d))/2 = t^2/2 := by
  unfold risk
  ring

theorem illustrated :
    let d : ℝ := 5/100
    let t : ℝ := 5/100
    t*(2*d-t) = 1/400 ∧ t^2/2 = 1/800 ∧ t*(2*(-d)-t) = -3/400 := by
  norm_num

/-- A budget based on the displacement of the CDF does not need the
future label. For a step distribution this is integrated by summing over
its constant intervals with nonnegative widths. -/
theorem score_cost {a b y : ℝ} (_ha : a ∈ Set.Icc (0:ℝ) 1) (hb : b ∈ Set.Icc (0:ℝ) 1)
    (hy : y ∈ Set.Icc (0:ℝ) 1) :
    (b-y)^2-(a-y)^2 ≤ |b-a| * (2 - |b-a|) := by
  rcases le_total a b with h|h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (show 0 ≤ 1-b+y by linarith [hb.2,hy.1])]
  · rw [abs_of_nonpos (sub_nonpos.mpr h)]
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (show 0 ≤ 1-y+b by linarith [hy.2,hb.1])]

open Finset
theorem step_budget {I : Type*} [Fintype I] (a b y width : I → ℝ) (limit : ℝ)
    (ha : ∀ i, a i ∈ Set.Icc (0:ℝ) 1) (hb : ∀ i, b i ∈ Set.Icc (0:ℝ) 1)
    (hy : ∀ i, y i ∈ Set.Icc (0:ℝ) 1) (hw : ∀ i, 0 ≤ width i)
    (cap : ∑ i, width i * (|b i-a i| * (2 - |b i-a i|)) ≤ limit) :
    ∑ i, width i * ((b i-y i)^2-(a i-y i)^2) ≤ limit := by
  refine le_trans (sum_le_sum fun i _ => ?_) cap
  exact mul_le_mul_of_nonneg_left (score_cost (ha i) (hb i) (hy i)) (hw i)

/-- Bracket the lower median before observing y. Adequate for a continuous
or discrete CDF with the stated quantile convention. -/
theorem median_bracket (H : ℝ → ℝ) (m old r : ℝ)
    (med : ∀ x, m ≤ x ↔ 1/2 ≤ H x)
    (lo : H (old-r) < 1/2) (hi : 1/2 ≤ H (old+r)) :
    |m-old| ≤ r := by
  have left : old-r < m := lt_of_not_ge (fun h => (not_le.mpr lo) ((med _).mp h))
  have right : m ≤ old+r := (med _).mpr hi
  rw [abs_le]
  constructor <;> linarith

theorem point_guard (old new y r : ℝ) (cap : |new-old| ≤ r) :
    |new-y| - |old-y| ≤ r := by
  have h := abs_add_le (new-old) (old-y)
  rw [sub_add_sub_cancel] at h
  linarith

/-- A small probability change can move the median by the entire gap. -/
theorem jump (a b gap : ℝ) (ha : a < 1/2) (hb : 1/2 ≤ b) :
    (if (1:ℝ)/2 ≤ b then (0:ℝ) else gap) -
    (if (1:ℝ)/2 ≤ a then (0:ℝ) else gap) = -gap := by
  split_ifs <;> linarith

end
end SignalRisk
