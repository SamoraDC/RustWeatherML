import Formal.FluxStability
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Algebra.Monoid
import Mathlib.Topology.Instances.Real.Lemmas

/-! Sensitivity of a fitted distribution to a box of input revisions.

The extremizers need not be the two observed inputs, or even physically
attainable when features depend on each other. No verification outcome enters.
Theorems are for real arithmetic and make no claim about IEEE-754 rounding. -/
namespace FluxEnvelope
open Flux Finset
noncomputable section
variable {K : Type*} [Fintype K]

def inside (l x h : K → ℝ) : Prop := ∀ k, l k ≤ x k ∧ x k ≤ h k
def maximum (l h c : K → ℝ) (k : K) := if 0 ≤ c k then h k else l k
def minimum (l h c : K → ℝ) (k : K) := if 0 ≤ c k then l k else h k
def lin (x c : K → ℝ) := ∑ k, x k * c k

omit [Fintype K] in
theorem vertices {l h : K → ℝ} (ord : ∀ k, l k ≤ h k) (c : K → ℝ) :
    inside l (minimum l h c) h ∧ inside l (maximum l h c) h := by
  constructor <;> intro k
  · unfold minimum
    split <;> simp [ord k]
  · unfold maximum
    split <;> simp [ord k]

theorem extreme {l x h : K → ℝ} (ok : inside l x h) (c : K → ℝ) :
    lin (minimum l h c) c ≤ lin x c ∧ lin x c ≤ lin (maximum l h c) c := by
  constructor
  · refine sum_le_sum fun k _ => ?_
    unfold minimum
    split
    · exact mul_le_mul_of_nonneg_right (ok k).1 (by assumption)
    · exact mul_le_mul_of_nonpos_right (ok k).2 (by linarith)
  · refine sum_le_sum fun k _ => ?_
    unfold maximum
    split
    · exact mul_le_mul_of_nonneg_right (ok k).2 (by assumption)
    · exact mul_le_mul_of_nonpos_right (ok k).1 (by linarith)

/-- For the full cube this column constraint is both necessary and sufficient.
The trainer uses a stronger, easily optimized common row budget. -/
theorem sharp_column (c : K → ℝ) :
    (∀ x : K → ℝ, (∀ k, |x k| ≤ 1) → |lin x c| ≤ 9/10) ↔ ∑ k, |c k| ≤ 9/10 := by
  constructor
  · intro safe
    let x : K → ℝ := fun k => if 0 ≤ c k then 1 else -1
    have b : ∀ k, |x k| ≤ 1 := by intro k; unfold x; split <;> norm_num
    have hit : lin x c = ∑ k, |c k| := by
      apply sum_congr rfl
      intro k _
      change (if 0 ≤ c k then (1:ℝ) else -1) * c k = _
      split
      · rw [one_mul, abs_of_nonneg (by assumption)]
      · rw [neg_one_mul, abs_of_neg (by linarith)]
    rw [← hit]
    exact (le_abs_self _).trans (safe x b)
  · intro bound x hx
    refine (abs_sum_le_sum_abs _ _).trans <| le_trans (sum_le_sum ?_) bound
    intro k _
    rw [abs_mul]
    simpa using mul_le_mul_of_nonneg_right (hx k) (abs_nonneg (c k))

def weight (n : ℕ) (a : K → ℕ → ℝ) (u : ℝ) (k : K) :=
  ∑ j ∈ range n, a k j * used n j u

/-- The pilot-rank CDF has a separate coefficient for each predictor. -/
theorem affine {n : ℕ} (hn : 0 < n) (a : K → ℕ → ℝ) (x : K → ℝ)
    {u : ℝ} (hu : 0 ≤ u) (pu : u ≤ 1) :
    cdf n (ratio a x) u = u + lin x (weight n a u) := by
  unfold cdf ratio lin weight
  simp only [add_mul, one_mul, sum_add_distrib, sum_mul, mul_sum, mul_assoc]
  rw [accumulated hn hu pu, sum_comm (s := range n) (t := univ)]

theorem attainable {n : ℕ} (hn : 0 < n) (a : K → ℕ → ℝ)
    {l x h : K → ℝ} (ok : inside l x h) {u : ℝ} (hu : 0 ≤ u) (pu : u ≤ 1) :
    cdf n (ratio a (minimum l h (weight n a u))) u ≤ cdf n (ratio a x) u ∧
    cdf n (ratio a x) u ≤ cdf n (ratio a (maximum l h (weight n a u))) u := by
  simp only [affine hn a _ hu pu]
  obtain ⟨lower,upper⟩ := extreme ok (weight n a u)
  exact ⟨add_le_add_right lower _, add_le_add_right upper _⟩

/-- Existence and uniqueness for a fixed normalized, bounded-slope profile.
The result supplies the roots used by both order comparisons below. -/
theorem inverse {n : ℕ} (hn : 0 < n) (d : ℕ → ℝ)
    (mass : ∑ j ∈ range n, d j = (n:ℝ))
    (safe : ∀ j ∈ range n, 1/10 ≤ d j ∧ d j ≤ 19/10)
    {p : ℝ} (low : 0 ≤ p) (high : p ≤ 1) :
    ∃! u, u ∈ Set.Icc (0:ℝ) 1 ∧ cdf n d u = p := by
  have cont : Continuous (cdf n d) := by
    unfold cdf used piece
    exact continuous_finsetSum _ fun j _ => continuous_const.mul
      ((continuous_id.min continuous_const).sub (continuous_id.min continuous_const))
  obtain ⟨z,o⟩ := endpoints hn d mass
  obtain ⟨u,hu,eq⟩ := intermediate_value_Icc (show (0:ℝ) ≤ 1 by norm_num)
    cont.continuousOn (show p ∈ Set.Icc (cdf n d 0) (cdf n d 1) by rw [z,o]; exact ⟨low,high⟩)
  refine ⟨u,⟨hu,eq⟩,?_⟩
  rintro v ⟨hv,hv'⟩
  rcases lt_trichotomy v u with h|h|h
  · linarith [strict hn d safe hv.1 h hu.2]
  · exact h
  · linarith [strict hn d safe hu.1 h hv.2]

/-- Even if the extremizing vertex jumps, both envelopes retain the same
slope bounds. The assumptions say that the displayed profile at each rank is
a lower or upper extremizer throughout the box. -/
theorem slope_envelope {n : ℕ} (hn : 0 < n) (a : K → ℕ → ℝ)
    (l h : K → ℝ) (pick : ℝ → K → ℝ)
    (belongs : ∀ u, inside l (pick u) h)
    (safe : ∀ x, inside l x h → ∀ j ∈ range n, 1/10 ≤ ratio a x j ∧ ratio a x j ≤ 19/10)
    (type_ :
      (∀ u ∈ Set.Icc (0:ℝ) 1, ∀ x, inside l x h →
        cdf n (ratio a (pick u)) u ≤ cdf n (ratio a x) u) ∨
      (∀ u ∈ Set.Icc (0:ℝ) 1, ∀ x, inside l x h →
        cdf n (ratio a x) u ≤ cdf n (ratio a (pick u)) u))
    {u v : ℝ} (hu : 0 ≤ u) (ord : u ≤ v) (hv : v ≤ 1) :
    (v-u)/10 ≤ cdf n (ratio a (pick v)) v - cdf n (ratio a (pick u)) u ∧
    cdf n (ratio a (pick v)) v - cdf n (ratio a (pick u)) u ≤ 19*(v-u)/10 := by
  have su := slope hn _ (safe _ (belongs u)) hu ord hv
  have sv := slope hn _ (safe _ (belongs v)) hu ord hv
  rcases type_ with extreme' | extreme' <;>
    have uu := extreme' u ⟨hu,ord.trans hv⟩ _ (belongs v) <;>
    have vv := extreme' v ⟨hu.trans ord,hv⟩ _ (belongs u) <;>
    constructor <;> linarith

theorem invert_bounded (f : ℝ → ℝ) (zero : f 0 = 0) (one : f 1 = 1)
    (bound : ∀ u v, 0 ≤ u → u ≤ v → v ≤ 1 →
      (v-u)/10 ≤ f v - f u ∧ f v - f u ≤ 19*(v-u)/10)
    {p : ℝ} (low : 0 ≤ p) (high : p ≤ 1) :
    ∃! u, u ∈ Set.Icc (0:ℝ) 1 ∧ f u = p := by
  have cont : ContinuousOn f (Set.Icc (0:ℝ) 1) := by
    apply Metric.continuousOn_iff.mpr
    intro u hu ε pos
    refine ⟨ε/2, by linarith, ?_⟩
    intro v hv close
    rw [Real.dist_eq, abs_lt] at close ⊢
    rcases le_total u v with h | h
    · constructor <;> linarith [bound u v hu.1 h hv.2]
    · constructor <;> linarith [bound v u hv.1 h hu.2]
  obtain ⟨u,hu,eq⟩ := intermediate_value_Icc (show (0:ℝ) ≤ 1 by norm_num)
    cont (show p ∈ Set.Icc (f 0) (f 1) by rw [zero,one]; exact ⟨low,high⟩)
  refine ⟨u,⟨hu,eq⟩,?_⟩
  rintro v ⟨hv,hv'⟩
  rcases le_total u v with h | h
  · linarith [bound u v hu.1 h hv.2]
  · linarith [bound v u hv.1 h hu.2]

/-- Each of the two ranks used in invert_extremes actually exists and is
unique. This also covers a degenerate box with coincident inputs. -/
theorem quantile_witnesses {n : ℕ} (hn : 0 < n) (a : K → ℕ → ℝ)
    (l h : K → ℝ) (ord : ∀ k, l k ≤ h k)
    (mass : ∀ k, ∑ j ∈ range n, a k j = 0)
    (safe : ∀ x, inside l x h → ∀ j ∈ range n, 1/10 ≤ ratio a x j ∧ ratio a x j ≤ 19/10)
    {p : ℝ} (low : 0 ≤ p) (high : p ≤ 1) :
    (∃! u, u ∈ Set.Icc (0:ℝ) 1 ∧ cdf n (ratio a (maximum l h (weight n a u))) u = p) ∧
    (∃! v, v ∈ Set.Icc (0:ℝ) 1 ∧ cdf n (ratio a (minimum l h (weight n a v))) v = p) := by
  have ends (x : K → ℝ) := endpoints hn _ (conserve a x n mass)
  constructor
  · refine invert_bounded (fun u => cdf n (ratio a (maximum l h (weight n a u))) u)
      (ends _).1 (ends _).2 ?_ low high
    intro u v hu huv hv
    refine slope_envelope hn a l h (fun r => maximum l h (weight n a r))
      (fun _ => (vertices ord _).2) safe (Or.inr ?_) hu huv hv
    intro z hz x hx
    exact (attainable hn a hx hz.1 hz.2).2
  · refine invert_bounded (fun u => cdf n (ratio a (minimum l h (weight n a u))) u)
      (ends _).1 (ends _).2 ?_ low high
    intro u v hu huv hv
    refine slope_envelope hn a l h (fun r => minimum l h (weight n a r))
      (fun _ => (vertices ord _).1) safe (Or.inl ?_) hu huv hv
    intro z hz x hx
    exact (attainable hn a hx hz.1 hz.2).1

/-- If the upper envelope reaches p at lo, and the lower one reaches p at hi,
then every admissible predictor's p-quantile lies between those ranks. -/
theorem invert_extremes {n : ℕ} (hn : 0 < n) (a : K → ℕ → ℝ)
    {l x h : K → ℝ} (ok : inside l x h)
    (safe : ∀ j ∈ range n, 1/10 ≤ ratio a x j ∧ ratio a x j ≤ 19/10)
    {lo hi u p : ℝ} (hl : lo ∈ Set.Icc (0:ℝ) 1) (hh : hi ∈ Set.Icc (0:ℝ) 1)
    (hx : u ∈ Set.Icc (0:ℝ) 1) (root : cdf n (ratio a x) u = p)
    (left : cdf n (ratio a (maximum l h (weight n a lo))) lo = p)
    (right : cdf n (ratio a (minimum l h (weight n a hi))) hi = p) :
    lo ≤ u ∧ u ≤ hi := by
  constructor
  · by_contra! bad
    linarith [(attainable hn a ok hl.1 hl.2).2, strict hn _ safe hx.1 bad hl.2]
  · by_contra! bad
    linarith [(attainable hn a ok hh.1 hh.2).1, strict hn _ safe hh.1 bad hx.2]

theorem logit_order {u v : ℝ} (hu : 0 < u) (ord : u ≤ v) (hv : v < 1) :
    Real.log (u/(1-u)) ≤ Real.log (v/(1-v)) := by
  have pu : 0 < 1-u := by linarith
  have pv : 0 < 1-v := by linarith
  apply Real.log_le_log (by positivity)
  apply (div_le_div_iff₀ pu pv).2
  linarith

/-- Translation into the target unit. The lower endpoint uses the largest
scale only for negative lower logit, the upper endpoint for positive upper logit. -/
theorem degrees {lo z hi l m h b s t : ℝ} (rank : lo ≤ z ∧ z ≤ hi)
    (location : l ≤ m ∧ m ≤ h) (scale : b ≤ s ∧ s ≤ t) (pos : 0 ≤ s) :
    l + (if 0 ≤ lo then b else t) * lo ≤ m + s*z ∧
    m + s*z ≤ h + (if 0 ≤ hi then t else b) * hi := by
  constructor
  · refine add_le_add location.1 <| le_trans ?_ (mul_le_mul_of_nonneg_left rank.1 pos)
    split
    · exact mul_le_mul_of_nonneg_right scale.1 (by assumption)
    · exact mul_le_mul_of_nonpos_right scale.2 (by linarith)
  · refine add_le_add location.2 <| le_trans (mul_le_mul_of_nonneg_left rank.2 pos) ?_
    split
    · exact mul_le_mul_of_nonneg_right scale.2 (by assumption)
    · exact mul_le_mul_of_nonpos_right scale.1 (by linarith)

end
end FluxEnvelope
