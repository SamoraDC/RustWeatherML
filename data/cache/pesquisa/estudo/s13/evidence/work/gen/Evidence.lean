import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic
set_option autoImplicit false

/-!
# How much better is the new model, really?

Two models forecast the same cases every day. The score of a day (`gain`) says how much smaller the error of the new
model was. This file turns the daily scores into a lower bound for the total true advantage of the new model, with a
chance of error `α`. Nothing is assumed about the weather, about independence between days or cities, or about how many
times the scoreboard is looked at: the bound holds at all times at once.

**True advantage.** The true advantage of day `i` is the gain expected on the eve of that day, from everything known
before its observations (`μ[X i | ℱ i]`). When the forecasts were issued `d` days before, it includes news that came
after they were issued. For the gain expected when they were issued (`μ[X i | ℱ (i - d)]`) there is a smaller bound, the
one of `lowerBound_valid_issued`.

**Fixed in advance.** Before the first observation one must fix the first day, the two systems, the rule that says which
cases count, `c`, the bet `l` and the level `α`. Another comparison, or a new start, needs its own share of `α`. Whether
a day counts may still be decided on its eve (`days_chosen_in_advance`).

The bound speaks about the days already scored. It does not say that the advantage will last. `EvidenceLimits.lean`
proves with examples that some tempting readings of the bound are false.
-/

open MeasureTheory Finset

namespace Evidence

/-- One case of a day: the two forecasts and what happened. -/
structure Case where
  old : ℝ
  new : ℝ
  obs : ℝ

/-- Mean disagreement between the two models on one day. When cases without a reading are left out of the list, it is
not known before the observations. No theorem in this file needs it to be known. -/
noncomputable def disagreement (day : List Case) : ℝ := (day.map fun k => |k.old - k.new|).sum / day.length

/-- Mean reduction of the absolute error on one day. One unit is `c` degrees, or the mean disagreement itself on a day
when that is more than `c`. A day without cases scores 0. -/
noncomputable def gain (c : ℝ) (day : List Case) : ℝ :=
  (day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum / day.length / max c (disagreement day)

/-- The gain of a day is always between -1 and 1, whatever is observed. -/
theorem gain_bounded {c : ℝ} (hc : 0 < c) (day : List Case) : |gain c day| ≤ 1 := by
  -- case by case, the two errors differ by at most the distance between the two forecasts
  have h : |(day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum| ≤
      (day.map fun k => |k.old - k.new|).sum := by
    induction day with
    | nil => simp
    | cons k day ih =>
      simp only [List.map_cons, List.sum_cons]
      refine (abs_add_le _ _).trans (add_le_add ?_ ih)
      simpa using abs_abs_sub_abs_le_abs_sub (k.old - k.obs) (k.new - k.obs)
  have hmax : 0 < max c (disagreement day) := lt_max_of_lt_left hc
  rw [gain, abs_div, abs_of_pos hmax, div_le_one hmax, abs_div, Nat.abs_cast]
  exact (div_le_div_of_nonneg_right h day.length.cast_nonneg).trans (le_max_right _ _)

/-- Price paid for the size of the bet `l`. -/
noncomputable def price (l : ℝ) : ℝ := -Real.log (1 - l) - l

/-- Lower bound for the total true advantage after `t` days, at error level `α`. -/
noncomputable def lowerBound (l α : ℝ) (x : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ i ∈ range t, x i - (Real.log (1 / α) + price l * ∑ i ∈ range t, x i ^ 2) / l

/-- The elementary inequality behind the method. -/
theorem exp_le_one_add {l x : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) (hx : -1 ≤ x) :
    Real.exp (l * x - price l * x ^ 2) ≤ 1 + l * x := by
  have hpos : ∀ s ∈ Set.Icc 0 l, 0 < 1 - s ∧ 0 < 1 + x * s := fun s hs =>
    ⟨by linarith [hs.2], by nlinarith [hs.1, hs.2]⟩
  -- for a fixed `x`, the gap between the logarithms of the two sides grows with the bet `s`, starting from 0
  let gap : ℝ → ℝ := fun s => Real.log (1 + x * s) - (x * s - price s * x ^ 2)
  have hd : ∀ s ∈ Set.Icc 0 l, HasDerivAt gap (s ^ 2 * x ^ 2 * (1 + x) / ((1 - s) * (1 + x * s))) s := by
    intro s hs
    obtain ⟨h1, h2⟩ := hpos s hs
    have hbet : HasDerivAt (fun s => x * s) x s := hasDerivAt_const_mul x
    have hprice := (((hasDerivAt_id s).const_sub 1).log h1.ne').neg.sub (hasDerivAt_id s)
    refine (((hbet.const_add 1).log h2.ne').sub (hbet.sub (hprice.mul_const (x ^ 2)))).congr_deriv ?_
    simp only [id]
    field
  have hmono : MonotoneOn gap (Set.Icc 0 l) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 l)
    (fun s hs => (hd s hs).continuousAt.continuousWithinAt)
    (fun s hs => (hd s (interior_subset hs)).hasDerivWithinAt) fun s hs => by
      obtain ⟨h1, h2⟩ := hpos s (interior_subset hs)
      have h3 : 0 ≤ 1 + x := by linarith
      positivity
  have h : gap 0 ≤ gap l := hmono ⟨le_rfl, hl0⟩ ⟨hl0, le_rfl⟩ hl0
  have h0 : gap 0 = 0 := by simp [gap, price]
  rw [mul_comm l x, ← Real.le_log_iff_exp_le (hpos l ⟨hl0, le_rfl⟩).2]
  linarith

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- Auxiliary: the price is never negative. -/
lemma price_nonneg {l : ℝ} (hl1 : l < 1) : 0 ≤ price l := by
  have h := Real.log_le_sub_one_of_pos (sub_pos.2 hl1)
  rw [price]
  linarith

/-- Auxiliary: the bet of one day multiplies the wealth by at most `exp 2`. -/
lemma norm_bet_le {m : MeasurableSpace Ω} {X : Ω → ℝ} (hb : ∀ ω, |X ω| ≤ 1) {l : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) :
    ∀ᵐ ω ∂μ, ‖Real.exp (l * (X ω - (μ[X | m]) ω) - price l * X ω ^ 2)‖ ≤ Real.exp 2 := by
  filter_upwards [ae_bdd_abs_condExp_of_ae_bdd_abs (m := m) (ae_of_all μ hb)] with ω hM
  have hprice := mul_nonneg (price_nonneg hl1) (sq_nonneg (X ω))
  have hluck : l * (X ω - (μ[X | m]) ω) ≤ l * 2 :=
    mul_le_mul_of_nonneg_left (by linarith [(abs_le.1 (hb ω)).2, (abs_le.1 hM).1]) hl0
  rw [Real.norm_of_nonneg (Real.exp_pos _).le, Real.exp_le_exp]
  linarith

/-- Auxiliary: the bet of one day does not make the wealth grow on average, whatever was known before that day (`m`). -/
lemma condExp_bet_le_one [IsFiniteMeasure μ] {m : MeasurableSpace Ω} (hm : m ≤ m0) {X : Ω → ℝ}
    (hX : AEStronglyMeasurable[m0] X μ) (hb : ∀ ω, |X ω| ≤ 1) {l : ℝ} (hl0 : 0 ≤ l) (hl1 : l < 1) :
    μ[fun ω => Real.exp (l * (X ω - (μ[X | m]) ω) - price l * X ω ^ 2) | m] ≤ᵐ[μ] 1 := by
  -- the factor is `A * Z`: `A` is known before the day and `Z` is at most linear in the score
  let A : Ω → ℝ := fun ω => Real.exp (-(l * (μ[X | m]) ω))
  let Z : Ω → ℝ := fun ω => Real.exp (l * X ω - price l * X ω ^ 2)
  have hAZ : (fun ω => Real.exp (l * (X ω - (μ[X | m]) ω) - price l * X ω ^ 2)) = A * Z := by
    ext ω
    rw [Pi.mul_apply, ← Real.exp_add]
    ring_nf
  have hZle : ∀ ω, Z ω ≤ l * X ω + 1 := fun ω =>
    (exp_le_one_add hl0 hl1 (abs_le.1 (hb ω)).1).trans_eq (add_comm _ _)
  have hXi : Integrable X μ := .of_bound hX 1 (ae_of_all _ hb)
  have hlin : Integrable (fun ω => l * X ω + 1) μ := (hXi.const_mul l).add (integrable_const 1)
  have hZ : Integrable Z μ := hlin.mono' (by fun_prop) (ae_of_all _ fun ω => by simpa [Z] using hZle ω)
  have hA : StronglyMeasurable[m] A :=
    Real.continuous_exp.comp_stronglyMeasurable (stronglyMeasurable_condExp.const_mul l).neg
  have hAZi : Integrable (A * Z) μ :=
    .of_bound ((hA.mono hm).aestronglyMeasurable.mul hZ.1) (Real.exp 2) (hAZ ▸ norm_bet_le hb hl0 hl1)
  rw [hAZ]
  filter_upwards [condExp_mul_of_stronglyMeasurable_left hA hAZi hZ, condExp_mono hZ hlin (ae_of_all _ hZle),
    (ContinuousLinearMap.mul ℝ ℝ l).comp_condExp_add_const_comm hm hXi 1] with ω h₁ h₂ h₃
  calc (μ[A * Z | m]) ω = A ω * (μ[Z | m]) ω := h₁
    _ ≤ A ω * (l * (μ[X | m]) ω + 1) := mul_le_mul_of_nonneg_left (h₂.trans_eq h₃.symm) (Real.exp_pos _).le
    _ ≤ A ω * Real.exp (l * (μ[X | m]) ω) := mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (Real.exp_pos _).le
    _ = 1 := by rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]

/-- Auxiliary: a product of bounded daily factors `≥ 0` with mean at most 1 given the past is a supermartingale. -/
lemma supermartingale_prod [IsFiniteMeasure μ] (ℱ : Filtration ℕ m0) {Y : ℕ → Ω → ℝ}
    (hY : ∀ i, StronglyMeasurable[ℱ (i + 1)] (Y i)) (h0 : ∀ i ω, 0 ≤ Y i ω) {C : ℝ}
    (hC : ∀ i, ∀ᵐ ω ∂μ, ‖Y i ω‖ ≤ C) (h1 : ∀ i, μ[Y i | ℱ i] ≤ᵐ[μ] 1) :
    Supermartingale (fun t ω => ∏ i ∈ range t, Y i ω) ℱ μ := by
  have hadp : StronglyAdapted ℱ fun t ω => ∏ i ∈ range t, Y i ω := fun t =>
    Finset.stronglyMeasurable_fun_prod _ fun i hi => (hY i).mono (ℱ.mono (mem_range.1 hi))
  have hYm : ∀ i, AEStronglyMeasurable (Y i) μ := fun i => ((hY i).mono (ℱ.le _)).aestronglyMeasurable
  have hint : ∀ t, Integrable (fun ω => ∏ i ∈ range t, Y i ω) μ := fun t => by
    induction t with
    | zero => simp
    | succ t ih => simpa only [prod_range_succ] using ih.mul_bdd (hYm t) (hC t)
  refine supermartingale_nat hadp hint fun t => ?_
  filter_upwards [condExp_mul_of_stronglyMeasurable_left (hadp t) ((hint t).mul_bdd (hYm t) (hC t))
    (.of_bound (hYm t) C (hC t)), h1 t] with ω hω h
  have hpos : 0 ≤ ∏ i ∈ range t, Y i ω := prod_nonneg fun i _ => h0 i ω
  simp only [prod_range_succ]
  exact hω.trans_le (mul_le_of_le_one_right hpos h)

/-- **Ville's inequality**: a supermartingale `≥ 0` started at 1 ever reaches `1 / α` with probability at most `α`. -/
lemma ville [IsProbabilityMeasure μ] {ℱ : Filtration ℕ m0} {N : ℕ → Ω → ℝ} (hN : Supermartingale N ℱ μ)
    (h0 : ∀ t ω, 0 ≤ N t ω) (h1 : N 0 = 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, 1 / α ≤ N t ω} ≤ ENNReal.ofReal α := by
  -- it is enough to look at the days up to `n`, for every `n`
  rw [Set.ofPred_exists, measure_iUnion_eq_iSup_accumulate]
  refine iSup_le fun n => ?_
  -- stop on the first day that reaches `1 / α`, or on day `n` if there is none
  let τ : Ω → WithTop ℕ := fun ω => (Function.hittingBtwn (N · ω) (Set.Ici (1 / α)) 0 n : ℕ)
  have hτ : IsStoppingTime ℱ τ := hN.stronglyAdapted.adapted.isStoppingTime_hittingBtwn measurableSet_Ici
  have hτn : ∀ ω, τ ω ≤ n := fun ω => WithTop.coe_le_coe.2 (Function.hittingBtwn_le _ _ _ _)
  have hmean : ∫ ω, stoppedValue N τ ω ∂μ ≤ 1 := by
    have h := hN.neg.expected_stoppedValue_mono (isStoppingTime_const ℱ 0) hτ (fun ω => bot_le) hτn
    simpa [stoppedValue, integral_neg, h1] using h
  have hmarkov : μ.real {ω | 1 / α ≤ stoppedValue N τ ω} ≤ α := by
    have h := (mul_meas_ge_le_integral_of_nonneg (ae_of_all μ fun ω => h0 (τ ω).untopA ω)
      (integrable_stoppedValue ℕ hτ hN.integrable hτn) (1 / α)).trans hmean
    rwa [one_div_mul_eq_div, div_le_one hα] at h
  refine (measure_mono fun ω hω => ?_).trans
    ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) hα.le).2 hmarkov)
  obtain ⟨t, ht, hω⟩ := Set.mem_accumulate.1 hω
  exact stoppedValue_hittingBtwn_mem (s := Set.Ici (1 / α)) ⟨t, ⟨t.zero_le, ht⟩, hω⟩

/-- **Guaranteed advantage.** With probability at least `1 - α`, the total true advantage is above the bound at every
time `t` simultaneously. The score `X i` must be final before the observations of day `i + 1`: use the same 24 hours for
every city, not local days. -/
theorem lowerBound_valid [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  -- a player who starts with 1 bets `l` on the new model every day: day `i` multiplies the wealth by `Y i`
  let Y : ℕ → Ω → ℝ := fun i ω => Real.exp (l * (X i ω - (μ[X i | ℱ i]) ω) - price l * X i ω ^ 2)
  have hY : ∀ i, StronglyMeasurable[ℱ (i + 1)] (Y i) := fun i => by
    have h₁ := hX i
    have h₂ : StronglyMeasurable[ℱ (i + 1)] (μ[X i | ℱ i]) := stronglyMeasurable_condExp.mono (ℱ.mono i.le_succ)
    fun_prop
  have hN : Supermartingale (fun t ω => ∏ i ∈ range t, Y i ω) ℱ μ :=
    supermartingale_prod ℱ hY (fun i ω => (Real.exp_pos _).le) (fun i => norm_bet_le (hb i) hl0.le hl1) fun i =>
      condExp_bet_le_one (ℱ.le i) ((hX i).mono (ℱ.le _)).aestronglyMeasurable (hb i) hl0.le hl1
  refine (measure_mono ?_).trans (ville hN (fun t ω => prod_nonneg fun i _ => (Real.exp_pos _).le)
    (funext fun _ => prod_range_zero _) hα)
  -- the true advantage falls below the bound only at times when the wealth is at least `1 / α`
  rintro ω ⟨t, ht⟩
  refine ⟨t, ?_⟩
  rw [lowerBound, le_sub_comm, div_le_iff₀ hl0] at ht
  rw [← Real.exp_sum, ← Real.log_le_iff_le_exp (by positivity)]
  simp only [mul_sub, sum_sub_distrib, ← mul_sum]
  linarith

/-- **A promotion is rarely wrong.** The chance that the bound is ever zero or more at a moment when the total true
advantage is zero or less is at most `α`. Nothing is assumed about the new model: it may have been better at first and
worse later. This is about the total so far, not about today. -/
theorem promotion_rarely_wrong [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0 ∧ 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  refine (measure_mono ?_).trans (lowerBound_valid ℱ hX hb hl0 hl1 hα)
  rintro ω ⟨t, hadv, hbound⟩
  exact ⟨t, hadv.trans hbound⟩

/-- **False promotion is rare.** If the total true advantage is never above zero, the bound ever reaches zero with
probability at most `α`. A model that was better for a while is outside this theorem: see `promotion_rarely_wrong`. -/
theorem false_promotion [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α)
    (hnull : ∀ t, ∀ᵐ ω ∂μ, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0) :
    μ {ω | ∃ t, 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  refine (measure_mono_ae ?_).trans (lowerBound_valid ℱ hX hb hl0 hl1 hα)
  filter_upwards [ae_all_iff.2 hnull] with ω hω ⟨t, ht⟩
  exact ⟨t, (hω t).trans ht⟩

/-- A day may be left out if that is decided on its eve: `A i` is the event that day `i` counts. The bound then speaks
about the days that count. -/
theorem days_chosen_in_advance [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {A : ℕ → Set Ω} (hA : ∀ i, MeasurableSet[ℱ i] (A i))
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (A i).indicator (μ[X i | ℱ i]) ω ≤
      lowerBound l α (fun i => (A i).indicator (X i) ω) t} ≤ ENNReal.ofReal α := by
  have hint : ∀ i, Integrable (X i) μ := fun i =>
    .of_bound ((hX i).mono (ℱ.le _)).aestronglyMeasurable 1 (ae_of_all _ (hb i))
  refine (measure_mono_ae ?_).trans (lowerBound_valid ℱ (X := fun i => (A i).indicator (X i))
    (fun i => (hX i).indicator (ℱ.mono i.le_succ _ (hA i))) (fun i ω => ?_) hl0 hl1 hα)
  · filter_upwards [ae_all_iff.2 fun i => condExp_indicator (hint i) (hA i)] with ω hω ⟨t, ht⟩
    exact ⟨t, by simpa only [hω] using ht⟩
  · by_cases h : ω ∈ A i <;> simp [h, hb i ω]

/-- The same bound for forecasts issued up to `d` days before the day they are judged on: the level `α` costs more. -/
noncomputable def lowerBoundIssued (d : ℕ) (l α : ℝ) (x : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ i ∈ range t, x i - ((d + 1) * Real.log ((d + 1) / α) + price l * ∑ i ∈ range t, x i ^ 2) / l

/-- With `d = 0` it is `lowerBound`. -/
lemma lowerBoundIssued_zero : lowerBoundIssued 0 = lowerBound := by
  ext
  simp [lowerBoundIssued, lowerBound]

/-- Auxiliary: the days before `t` split into `d + 1` groups. Group `j` has the days `j`, `j + (d + 1)`,
`j + 2 * (d + 1)`, ... -/
lemma sum_groups (d t : ℕ) (f : ℕ → ℝ) :
    ∑ j ∈ range (d + 1), ∑ k ∈ range ((t + d - j) / (d + 1)), f ((d + 1) * k + j) = ∑ i ∈ range t, f i := by
  have hlt : ∀ j k, j < d + 1 → (k < (t + d - j) / (d + 1) ↔ (d + 1) * k + j < t) := fun j k hj => by
    rw [← Nat.add_one_le_iff, Nat.le_div_iff_mul_le d.add_one_pos, mul_comm, mul_add_one]
    omega
  rw [sum_sigma']
  refine sum_nbij' (fun x => (d + 1) * x.2 + x.1) (fun i => ⟨i % (d + 1), i / (d + 1)⟩) ?_ ?_ ?_ ?_ fun _ _ => rfl
  · rintro ⟨j, k⟩ h
    simp only [mem_sigma, mem_range] at h ⊢
    exact (hlt j k h.1).1 h.2
  · intro i hi
    have hj := Nat.mod_lt i d.add_one_pos
    simp only [mem_sigma, mem_range] at hi ⊢
    exact ⟨hj, (hlt _ _ hj).2 (by rwa [Nat.div_add_mod])⟩
  · rintro ⟨j, k⟩ h
    simp only [mem_sigma, mem_range] at h
    simp [Nat.mul_add_div, Nat.mod_eq_of_lt h.1, Nat.div_eq_of_lt h.1]
  · exact fun i _ => Nat.div_add_mod i (d + 1)

/-- **Guaranteed advantage at the time of issue.** The score `X i` judges forecasts issued up to `d` days before day
`i`, and here `ℱ n` is what is known when forecasts are issued on day `n`. With probability at least `1 - α`, the total
of the gains expected when the oldest of them were issued (`μ[X i | ℱ (i - d)]`) is above `lowerBoundIssued` at every
time `t` simultaneously. Days are counted from the first issue. -/
theorem lowerBound_valid_issued [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) (d : ℕ) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ (i - d)]) ω ≤ lowerBoundIssued d l α (fun i => X i ω) t} ≤
      ENNReal.ofReal α := by
  have hd : (0 : ℝ) < d + 1 := by positivity
  -- each group of `sum_groups` is an ordinary scoreboard: a score is known before the next forecast is issued
  let 𝒢 (j : ℕ) : Filtration ℕ m0 :=
    ⟨fun k => ℱ ((d + 1) * k + j - d), fun a b h => ℱ.mono (by gcongr), fun k => ℱ.le _⟩
  let wrong (j : ℕ) : Set Ω := {ω | ∃ n, ∑ k ∈ range n, (μ[X ((d + 1) * k + j) | ℱ ((d + 1) * k + j - d)]) ω ≤
    lowerBound l (α / (d + 1)) (fun k => X ((d + 1) * k + j) ω) n}
  have hwrong (j : ℕ) : μ (wrong j) ≤ ENNReal.ofReal (α / (d + 1)) :=
    lowerBound_valid (𝒢 j) (X := fun k => X ((d + 1) * k + j))
      (fun k => (hX _).mono (ℱ.mono (by rw [mul_add]; omega))) (fun k => hb _) hl0 hl1 (by positivity)
  calc _ ≤ μ (⋃ j ∈ range (d + 1), wrong j) := measure_mono ?_
    _ ≤ ∑ j ∈ range (d + 1), μ (wrong j) := measure_biUnion_finset_le _ _
    _ ≤ ∑ _j ∈ range (d + 1), ENNReal.ofReal (α / (d + 1)) := sum_le_sum fun j _ => hwrong j
    _ = ENNReal.ofReal α := by
      rw [← ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity, sum_const, card_range, nsmul_eq_mul]
      push_cast
      rw [mul_div_cancel₀ _ hd.ne']
  -- if no group is wrong, the total is above the sum of their bounds, which is `lowerBoundIssued`
  rintro ω ⟨t, ht⟩
  by_contra hω
  simp only [wrong, Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hω
  have h := sum_lt_sum_of_nonempty nonempty_range_add_one fun j hj => hω j hj ((t + d - j) / (d + 1))
  simp only [lowerBound, sum_sub_distrib, ← sum_div, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul,
    one_div_div, sum_groups d t fun i => X i ω, sum_groups d t fun i => X i ω ^ 2,
    sum_groups d t fun i => (μ[X i | ℱ (i - d)]) ω] at h
  push_cast at h
  exact ht.not_gt h

end Evidence

run_cmd do
  let env ← Lean.getEnv
  if (← Lean.MonadLog.hasErrors) then throwError "not saved"
  Lean.writeModule (env.setMainModule `Draft.Evidence) "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work/lib/Draft/Evidence.olean"
