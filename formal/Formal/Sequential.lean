import Formal.Evidence
import Formal.SensorGaps

/-!
Prospective comparison in forecast-audit. Each index represents an entire UTC
day, not one hour or one city. The four initial indices have zero gain.
All code below uses unbounded integers or real numbers. The file does not
verify the Rust parser, enforce genuine time stamps or authorize a restart.
-/
open Finset MeasureTheory

namespace Sequential

/-- Fixed point scale used only for the dimensionless score. -/
def scale : ℤ := 10000000000

def contribution (n d : ℤ) : ℤ :=
  let u := (n*scale) / d
  u + (-2 * 1931471808 * u * u) / (scale*scale)

def fee (k : ℕ) : ℤ := (46060 + 6932 * (k:ℤ)) * (scale / 1000)

def ledger (k : ℕ) (n d : ℕ → ℤ) (t : ℕ) : ℤ :=
  (∑ i ∈ range t, contribution (n i) (d i)) - fee k

noncomputable section

def units (z : ℤ) := (z:ℝ)/10000000000

def charged (x : ℝ) := x - 2 * (1931471808/10000000000) * x^2

def risk (k : ℕ) : ℝ := 1/(20*2^k)

/-- All valid times of UTC day v are settled before day v+2. At the start
of the day three days before v, even the first deadline is still in range.
Here timestamps are seconds from the start of the first issue day. -/
theorem clocks (v h lead lag : ℕ) (hh : h < 24) (hp : lead ≤ 3) (hl : lag ≤ 86400) :
    let target := (v+3)*86400 + h*3600
    v*86400 ≤ target - lead*86400 ∧ target+lag < (v+5)*86400 ∧
    v+4-4=v := by dsimp; omega

theorem three_insufficient :
    4*86400 ≤ (3*86400+23*3600)+86400 ∧ (3*86400+23*3600)+86400 < 5*86400 := by norm_num

/-- At any joint minimizer (one y per instrument, shared across leads)
the absolute size of the daily gain is bounded by total disagreement. -/
theorem bounded {I : Type*} [Fintype I] (a b y : I → ℝ) {D : ℝ} (hD : 0 < D)
    (big : ∑ i, |a i-b i| ≤ D) :
    |(∑ i, QuantileAudit.point (a i) (b i) (y i))/D| ≤ 1 := by
  rw [abs_div, abs_of_pos hD, div_le_one hD]
  exact (abs_sum_le_sum_abs _ _).trans
    ((sum_le_sum fun i _ => SensorGaps.coarse (a i) (b i) (y i)).trans big)

/-- Missing readings do not reward abstaining. If every reading is
absent, a common y below all forecasts and one above all forecasts give
opposite gains, hence the worst score cannot be positive. -/
theorem absent {n shift : ℝ} (left : n ≤ shift) (right : n ≤ -shift) : n ≤ 0 := by linarith

lemma div_bounds (a : ℤ) {b : ℤ} (hb : 0 < b) :
    ((a / b : ℤ) : ℝ) ≤ (a:ℝ) / b ∧ (a:ℝ) / b < ((a / b : ℤ) : ℝ) + 1 := by
  have pos : 0 < (b:ℝ) := by exact_mod_cast hb
  rw [le_div_iff₀ pos, div_lt_iff₀ pos]
  exact ⟨by exact_mod_cast Int.ediv_mul_le a hb.ne', by exact_mod_cast Int.lt_ediv_add_one_mul_self a hb⟩

lemma first_round (n : ℤ) {d : ℤ} (h : 0 < d) :
    units (n*scale/d) ≤ (n:ℝ)/d ∧ (n:ℝ)/d < units (n*scale/d) + 1/10000000000 := by
  have e := div_bounds (n * scale) h
  unfold units scale at *
  push_cast at *
  rw [mul_div_right_comm] at e
  constructor <;> linarith [e.1,e.2]

lemma second_round (u : ℤ) :
    let z := u + (-2*1931471808*u*u)/(scale*scale)
    units z ≤ charged (units u) ∧ charged (units u) < units z + 1/10000000000 := by
  have e := div_bounds (-2*1931471808*u*u) (b := scale*scale) (by norm_num [scale])
  dsimp only [units,charged,scale] at *
  push_cast at *
  constructor <;> linarith [e.1,e.2]

/-- The order of the directed roundings matters for negative values.
The deterministic numerical cost is strictly less than three units per day. -/
theorem rounding (n : ℤ) {d : ℤ} (h : 0 < d) (good : |(n:ℝ)/d| ≤ 1) :
    units (contribution n d) ≤ charged ((n:ℝ)/d) ∧
    charged ((n:ℝ)/d) < units (contribution n d) + 3/10000000000 := by
  let x := (n:ℝ)/d
  let v := units (n*scale/d)
  have hv : v ≤ x ∧ x < v+1/10000000000 := first_round n h
  have hx : -1 ≤ x ∧ x ≤ 1 := abs_le.mp good
  let c := 1-2*(1931471808/10000000000:ℝ)*(x+v)
  have h1 : 0 ≤ c := by unfold c; linarith [hv.1,hx.2]
  have h2 : c ≤ 2 := by unfold c; linarith [hv.2,hx.1]
  have e : charged x - charged v = (x-v)*c := by unfold charged c; ring
  have r : units (contribution n d) ≤ charged v ∧
      charged v < units (contribution n d)+1/10000000000 := second_round (n*scale/d)
  change units (contribution n d) ≤ charged x ∧ charged x < _
  have d₀ : 0 ≤ x-v := by linarith [hv.1]
  constructor
  · linarith [mul_nonneg d₀ h1,r.1]
  · linarith [mul_le_mul_of_nonneg_left h2 d₀,hv.2,r.2]

lemma price : Evidence.price (1/2) ≤ 1931471808/10000000000 := by
  rw [Evidence.price, show (1:ℝ)-1/2=2⁻¹ by norm_num, Real.log_inv]
  linarith [Real.log_two_lt_d9]

lemma level (k : ℕ) : 2 * (5 * Real.log (5 / risk k)) ≤ units (fee k) := by
  have h : (5:ℝ) / risk k = (2*5)^2 * 2^k := by unfold risk; field_simp; ring
  rw [h,Real.log_mul (by norm_num) (by positivity),Real.log_pow,Real.log_pow,
    Real.log_mul (by norm_num) (by norm_num)]
  have hk := mul_le_mul_of_nonneg_left Real.log_two_lt_d9.le (Nat.cast_nonneg (α:=ℝ) k)
  norm_num [fee,units,scale]
  linarith [Real.log_two_lt_d9, Real.log_five_lt_d9, Nat.cast_nonneg (α:=ℝ) k]

lemma risk_positive (k : ℕ) : 0 < risk k := by unfold risk; positivity

theorem conservative (k : ℕ) (n d : ℕ → ℤ) (t : ℕ)
    (pos : ∀ i, 0 < d i) (hb : ∀ i, |(n i : ℝ)/d i| ≤ 1) :
    units (ledger k n d t) ≤
      Evidence.lowerBoundIssued 4 (1/2) (risk k) (fun i => (n i:ℝ)/d i) t := by
  let x := fun i => (n i:ℝ)/d i
  have one (i : ℕ) :
      units (contribution (n i) (d i)) ≤ x i - 2*Evidence.price (1/2)*(x i)^2 := by
    have r := (rounding (n i) (pos i) (hb i)).1
    unfold charged at r
    change _ ≤ x i - 2*(1931471808/10000000000)*(x i)^2 at r
    linarith [mul_le_mul_of_nonneg_right price (sq_nonneg (x i))]
  have all := sum_le_sum (s:=range t) (fun i _ => one i)
  rw [sum_sub_distrib, ← mul_sum] at all
  have start : units (ledger k n d t) =
      ∑ i ∈ range t, units (contribution (n i) (d i)) - units (fee k) := by
    simp [ledger,units,sum_div,sub_div]
  rw [start]
  have bound := level k
  unfold Evidence.lowerBoundIssued
  norm_num only [Nat.cast_ofNat,show (4:ℝ)+1=5 by norm_num]
  dsimp [x] at all
  linarith

/-- This is about the accumulated conditional expectations of the *bounded
daily score*. The hypotheses on arrival and reporting are indispensable. -/
theorem valid {Ω : Type*} {m : MeasurableSpace Ω} {μ : Measure Ω}
    [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m) (k : ℕ)
    (n d : ℕ → Ω → ℤ)
    (pos : ∀ i ω, 0 < d i ω)
    (hb : ∀ i ω, |(n i ω:ℝ)/d i ω| ≤ 1)
    (hm : ∀ i, StronglyMeasurable[ℱ (i+1)] (fun ω => (n i ω:ℝ)/d i ω)) :
    μ {ω | ∃ t, (∑ i ∈ range t, (μ[(fun w => (n i w:ℝ)/d i w) | ℱ (i-4)]) ω) ≤
      units (ledger k (fun i => n i ω) (fun i => d i ω) t)} ≤ ENNReal.ofReal (risk k) := by
  apply le_trans _ (Evidence.lowerBound_valid_issued (μ:=μ) ℱ 4 hm hb
    (show (0:ℝ)<1/2 by norm_num) (by norm_num) (risk_positive k))
  apply measure_mono
  rintro ω ⟨t,ht⟩
  exact ⟨t,ht.trans (conservative k (fun i => n i ω) (fun i => d i ω) t
    (fun i => pos i ω) (fun i => hb i ω))⟩

/-- All-zero padding places each total in the filtration from the first
issuance. It neither adds a gain nor spends the fixed charge twice. -/
theorem padded (n d : ℕ → ℤ) (k t : ℕ) :
    ledger k (fun i => if i < 4 then 0 else n (i-4))
      (fun i => if i < 4 then 1 else d (i-4)) (4+t) = ledger k n d t := by
  unfold ledger
  rw [sum_range_add]
  have hz : contribution 0 1 = 0 := by decide
  simp only [show ∀ i : ℕ, ¬4+i < 4 by intro i; omega,if_false, Nat.add_sub_cancel_left]
  have h : (∑ i ∈ range 4, contribution (if i<4 then 0 else n (i-4))
      (if i<4 then 1 else d (i-4))) = 0 := by
    exact sum_eq_zero fun i hi => by rw [if_pos (mem_range.mp hi),if_pos (mem_range.mp hi),hz]
  rw [h,zero_add]

theorem best_day {x : ℝ} (h : x ≤ 1) : charged x ≤ charged 1 := by
  have c : 0 ≤ 1-2*(1931471808/10000000000:ℝ)*(1+x) := by linarith
  unfold charged
  nlinarith [mul_nonneg (sub_nonneg.mpr h) c]

theorem even_perfect_needs_time : (75:ℝ)*charged 1 < units (fee 0) ∧
    units (fee 0) < (76:ℝ)*charged 1 := by norm_num [units,fee,scale,charged]

theorem too_early (n d : ℕ → ℤ) (t : ℕ) (short : t ≤ 75)
    (hd : ∀ i, 0 < d i) (hb : ∀ i, |(n i:ℝ)/d i| ≤ 1) :
    units (ledger 0 n d t) < 0 := by
  have one (i : ℕ) := (rounding (n i) (hd i) (hb i)).1.trans (best_day (abs_le.mp (hb i)).2)
  have upper := sum_le_sum (s:=range t) (fun i _ => one i)
  rw [sum_const, card_range, nsmul_eq_mul] at upper
  have h : (t:ℝ) ≤ 75 := by exact_mod_cast short
  have pos : 0 ≤ charged 1 := by norm_num [charged]
  have eq : units (ledger 0 n d t) =
      ∑ i ∈ range t, units (contribution (n i) (d i)) - units (fee 0) := by
    simp [ledger,units,sum_div,sub_div]
  rw [eq]
  linarith [even_perfect_needs_time.1, mul_le_mul_of_nonneg_right h pos]

end
end Sequential
