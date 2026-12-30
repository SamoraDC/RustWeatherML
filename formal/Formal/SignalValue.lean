import Formal.TransferCost

/-!
Informational value of a forecast used only as a correction.
All sums have fixed evaluation weights absorbed in l and q. The proof
is pointwise in the realized sample and grants no prescience. In particular
the matched constant is an accounting comparator, not a live predictor.
-/
namespace SignalValue

open Finset TransferCost
noncomputable section

variable {I : Type*} [Fintype I]

/-- A convex pool is monotone whenever both component CDFs are. -/
theorem pool_order {x₁ x₂ y₁ y₂ w : ℝ} (hx : x₁ ≤ x₂) (hy : y₁ ≤ y₂)
    (lo : 0 ≤ w) (hi : w ≤ 1) :
    (1-w)*x₁+w*y₁ ≤ (1-w)*x₂+w*y₂ :=
  add_le_add (mul_le_mul_of_nonneg_left hx (sub_nonneg.mpr hi))
    (mul_le_mul_of_nonneg_left hy lo)

/-- Square-loss integrand in the CRPS. y is the verifying step function.
The quadratic coefficient is observable before y. -/
theorem integrand (f g y w : ℝ) :
    ((1-w)*f+w*g-y)^2-(f-y)^2 = change (2*(f-y)*(g-f)) ((g-f)^2) w := by
  unfold change
  ring

/-- Alternative form requiring only the two realized scores and disagreement. -/
theorem paired (f g y w : ℝ) :
    (f-y)^2-((1-w)*f+w*g-y)^2 =
    w*((f-y)^2-(g-y)^2)+w*(1-w)*(g-f)^2 := by ring

theorem identical (f y w : ℝ) :
    ((1-w)*f+w*f-y)^2 = (f-y)^2 := by ring

def center (q w : I → ℝ) := (∑ i, q i*w i) / (∑ i, q i)

theorem matched (q w : I → ℝ) (hq : 0 < ∑ i, q i) :
    ∑ i, q i * (w i - center q w) = 0 := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul]
  unfold center
  rw [mul_div_cancel₀ _ hq.ne', sub_self]

theorem center_unit (q w : I → ℝ) (hp : ∀ i, 0 ≤ q i)
    (hs : 0 < ∑ i, q i) (hw : ∀ i, w i ∈ Set.Icc (0:ℝ) 1) :
    center q w ∈ Set.Icc (0:ℝ) 1 := by
  unfold center
  constructor
  · exact div_nonneg (sum_nonneg fun i _ => mul_nonneg (hp i) (hw i).1) hs.le
  · rw [div_le_iff₀ hs, one_mul]
    exact sum_le_sum fun i _ => mul_le_of_le_one_right (hp i) (hw i).2

def information (l w : I → ℝ) (c : ℝ) := ∑ i, -l i * (w i - c)
def variation (q w : I → ℝ) (c : ℝ) := ∑ i, q i * (w i - c)^2
def premium (l q w : I → ℝ) (c : ℝ) :=
  ∑ i, (change (l i) (q i) c - change (l i) (q i) (w i))

/-- The exact value of selective corrections beyond a constant with equal
quadratic-cost-weighted intensity. No division by a single disagreement. -/
theorem split (l q w : I → ℝ) (c : ℝ) (balance : ∑ i, q i * (w i-c) = 0) :
    premium l q w c = information l w c - variation q w c := by
  calc
    _ = information l w c - variation q w c - 2*c*(∑ i, q i * (w i-c)) := by
      unfold premium information variation
      rw [mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
      apply sum_congr rfl
      intro i _
      unfold change
      ring
    _ = _ := by rw [balance, mul_zero, sub_zero]

theorem helpful_iff (l q w : I → ℝ) (c : ℝ) (balance : ∑ i, q i * (w i-c) = 0) :
    0 < premium l q w c ↔ variation q w c < information l w c := by
  rw [split l q w c balance, sub_pos]

theorem cost_nonneg (q w : I → ℝ) (c : ℝ) (hp : ∀ i, 0 ≤ q i) :
    0 ≤ variation q w c :=
  sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

/-- The linear coefficient might account for a common directional gain
but contain no information about which forecasts to correct. -/
theorem constant_response (l q w : I → ℝ) (c k : ℝ)
    (balance : ∑ i, q i * (w i-c) = 0) (h : ∀ i, l i = k*q i) :
    premium l q w c = -variation q w c := by
  have hi : information l w c = 0 := by
    calc
      _ = -k*(∑ i, q i * (w i-c)) := by
        unfold information
        rw [mul_sum]
        apply sum_congr rfl
        intro i _
        rw [h i]
        ring
      _ = _ := by rw [balance, mul_zero]
  rw [split l q w c balance, hi, zero_sub]

/-- To beat a fixed external target one must first erase the deficit of
the constant pool. The target and the ceiling are in percentage points. -/
theorem needed (l q w : I → ℝ) (c base ceiling target adapted : ℝ)
    (balance : ∑ i, q i * (w i-c) = 0)
    (decompose : adapted = base + 100*premium l q w c)
    (cap : base ≤ ceiling) (hit : target ≤ adapted) :
    target - ceiling + 100*variation q w c ≤ 100*information l w c := by
  rw [split l q w c balance] at decompose
  linarith

/-- A positive association alone need not repay the variability of the gate. -/
theorem weak_flag_counterexample :
    let w : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0
    let l : Fin 2 → ℝ := fun i => if i = 0 then -3/10 else -1/5
    let q : Fin 2 → ℝ := fun _ => 1
    0 < information l w (1/2) ∧ premium l q w (1/2) < 0 := by
  norm_num [information, premium, change, Fin.sum_univ_two]

end
end SignalValue
