import Formal.NormalRisk
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
A pre-issuance limit on CRPS harm from widening a Gaussian forecast. The
observation-dependent endpoints of the interval are retrospective targets,
never inputs at issue time. The exact-real proofs refer to NormalRisk.score.
-/
namespace ScaleWarning
noncomputable section
open Real NormalRisk Finset

def k : ℝ := 1/√(2*π)
def c : ℝ := 1/√π
def harm : ℝ := (√2-1)/√π
def label (e s : ℝ) : ℝ := -fee k c (e/s)
def gain (e s t : ℝ) : ℝ := score k c e s - score k c e t

theorem k_pos : 0 < k := by unfold k; positivity

theorem normalization : 2*k = c*√2 := by
  unfold k c
  rw [Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 2)]
  have hp : 0 < √π := by positivity
  have h : 0 < √(2:ℝ) := by positivity
  have sq := sq_sqrt (by norm_num : (0:ℝ) ≤ 2)
  field_simp
  nlinarith

theorem harm_identity : harm = 2*k-c := by
  rw [normalization]
  unfold harm c
  ring

/-- No second derivative or Taylor truncation. The two supporting
planes apply at arbitrary positive endpoint scales. -/
theorem bracket (e : ℝ) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) :
    (t-s)*label e t ≤ gain e s t ∧ gain e s t ≤ (t-s)*label e s := by
  have l := score_plane k_pos.le hs c e t e
  have r := score_plane k_pos.le ht c e s e
  unfold gain label
  constructor <;> nlinarith

theorem label_exp (e s : ℝ) :
    label e s = c*(1-exp ((log 2-(e/s)^2)/2)) := by
  have a : exp ((log 2-(e/s)^2)/2) = √2 * exp (-((e/s)^2)/2) := by
    rw [show (log 2-(e/s)^2)/2 = log 2/2 + (-((e/s)^2)/2) by ring,
      exp_add, exp_half, exp_log (by norm_num : (0:ℝ) < 2)]
  rw [a]
  unfold label fee density
  rw [← mul_assoc 2 k, normalization]
  ring

theorem positive_label (e s : ℝ) : 0 < label e s ↔ log 2 < (e/s)^2 := by
  have hc : 0 < c := by unfold c; positivity
  rw [label_exp, mul_pos_iff_of_pos_left hc, sub_pos, exp_lt_one_iff]
  constructor <;> intro h <;> linarith

theorem bounded (e s : ℝ) : -harm ≤ label e s ∧ label e s ≤ c := by
  have z : 0 < exp (-((e/s)^2)/2) := exp_pos _
  have h : exp (-((e/s)^2)/2) ≤ 1 :=
    Real.exp_le_one_iff.mpr (by nlinarith [sq_nonneg (e/s)])
  have lo := mul_nonneg k_pos.le z.le
  have hi := mul_le_of_le_one_right k_pos.le h
  rw [harm_identity]
  unfold label fee density
  constructor <;> linarith

theorem extrema (e : ℝ) {s t : ℝ} (hs : 0 < s) (h : s ≤ t) :
    -(t-s)*harm ≤ gain e s t ∧ gain e s t ≤ (t-s)*c := by
  have b := bracket e hs (hs.trans_le h)
  have w := sub_nonneg.mpr h
  constructor
  · rw [neg_mul, ← mul_neg]
    exact (mul_le_mul_of_nonneg_left (bounded e t).1 w).trans b.1
  · exact b.2.trans (mul_le_mul_of_nonneg_left (bounded e s).2 w)

/-- Worst case is attained at the forecast median. -/
theorem exact_at_center (s t : ℝ) : gain 0 s t = -(t-s)*harm := by
  rw [harm_identity]
  unfold gain score fee density
  simp only [zero_div, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    neg_zero, exp_zero, zero_mul, zero_add]
  ring

theorem conservative : harm < 234/1000 := by
  have h : √(2:ℝ) < 14143/10000 := by
    nlinarith [sq_sqrt (by norm_num : (0:ℝ) ≤ 2)]
  have p : 1772/1000 < √π := by
    nlinarith [sq_sqrt pi_pos.le, sqrt_nonneg π, pi_gt_d2]
  unfold harm
  apply (div_lt_iff₀ (by positivity : 0 < √π)).mpr
  linarith

theorem guard (e budget : ℝ) {s t : ℝ} (hs : 0 < s) (h : s ≤ t)
    (accepted : (t-s)*(234/1000) ≤ budget) :
    score k c e t - score k c e s ≤ budget := by
  have z := (extrema e hs h).1
  have w := mul_le_mul_of_nonneg_left conservative.le (sub_nonneg.mpr h)
  unfold gain at z
  linarith

theorem weighted {I : Type*} [Fintype I] (w e s t : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 < s i) (ht : ∀ i, 0 < t i) :
    (∑ i, w i*((t i-s i)*label (e i) (t i))) ≤ (∑ i, w i*gain (e i) (s i) (t i)) ∧
    (∑ i, w i*gain (e i) (s i) (t i)) ≤ (∑ i, w i*((t i-s i)*label (e i) (s i))) := by
  constructor
  · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (bracket _ (hs i) (ht i)).1 (hw i)
  · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (bracket _ (hs i) (ht i)).2 (hw i)

end
end ScaleWarning
