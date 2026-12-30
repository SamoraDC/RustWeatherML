import Formal.Apprentice
import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic

/-!
# How much better is the new model, really?

Two models forecast the same cases every day. This file turns the daily scores into a guaranteed lower bound for the
true advantage of the new model. Nothing is assumed about the weather, about independence between days or cities, or
about how many times the scoreboard is looked at: the bound holds at all times at once.

"True advantage of day `i`" means the gain expected from everything known before the observations of that day
(`μ[X i | ℱ i]`): it is what remains after removing luck.
-/

open MeasureTheory Finset

namespace Evidence

/-- One case of a day: the two forecasts and what happened. -/
structure Case where
  old : ℝ
  new : ℝ
  obs : ℝ

/-- Mean disagreement between the two models on one day. It is known before the observations. -/
noncomputable def disagreement (day : List Case) : ℝ := (day.map fun k => |k.old - k.new|).sum / day.length

/-- Mean reduction of the absolute error on one day, in units of `c` degrees
(of the disagreement itself on the rare days when the two models disagree by more than `c`). -/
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

/-- Guaranteed total advantage after `t` days, at error level `α`. -/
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

/-- **Guaranteed advantage.** With probability at least `1 - α`, the true total advantage is above the bound at every
time `t` simultaneously. -/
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

/-- **False promotion is rare.** If the new model were never truly better so far, the bound would become positive, now
or on any later day, with probability at most `α`. -/
theorem false_promotion [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α)
    (hnull : ∀ t, ∀ᵐ ω ∂μ, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0) :
    μ {ω | ∃ t, 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  refine (measure_mono_ae ?_).trans (lowerBound_valid ℱ hX hb hl0 hl1 hα)
  filter_upwards [ae_all_iff.2 hnull] with ω hω ⟨t, ht⟩
  exact ⟨t, (hω t).trans ht⟩

end Evidence


/-!
# Programs that run, with exact arithmetic

The other files speak about real numbers. These definitions are programs over rational numbers: no rounding anywhere.
They are used in two ways. `solve` is the reference against which the Rust code is tested with random histories.
`certifiedGain` reads real forecasts and observations in hundredths of a degree and returns the guaranteed advantage of
the new model. The theorems say that the programs compute what the mathematics means.
-/

open MeasureTheory Finset

namespace Exact

open MasterApprentice MasterApprentice.Memory

/-- One past hour in rational numbers. -/
structure ObsQ (p : ℕ) where
  dir : Vector ℚ p
  weight : ℚ
  resid : ℚ

/-- The state of a station in rational numbers. -/
structure MemoryQ (p : ℕ) where
  S : Vector (Vector ℚ p) p
  b : Vector ℚ p

variable {p : ℕ}

/-- The same hour as real numbers. -/
noncomputable def ObsQ.toReal (o : ObsQ p) : Obs p := ⟨fun i => (o.dir[i] : ℝ), o.weight, o.resid⟩

/-- The same state as real numbers. -/
noncomputable def MemoryQ.toReal (m : MemoryQ p) : Memory p :=
  ⟨Matrix.of fun i j => (m.S[i][j] : ℝ), fun i => (m.b[i] : ℝ)⟩

def MemoryQ.empty : MemoryQ p := ⟨Vector.replicate p (Vector.replicate p 0), Vector.replicate p 0⟩

def MemoryQ.learn (m : MemoryQ p) (o : ObsQ p) : MemoryQ p :=
  ⟨Vector.ofFn fun i => Vector.ofFn fun j => m.S[i][j] + o.weight * (o.dir[i] * o.dir[j]),
   Vector.ofFn fun i => m.b[i] + o.weight * o.resid * o.dir[i]⟩

def MemoryQ.fade (γ : ℚ) (m : MemoryQ p) : MemoryQ p :=
  ⟨Vector.ofFn fun i => Vector.ofFn fun j => γ * m.S[i][j], Vector.ofFn fun i => γ * m.b[i]⟩

/-- The memory after a list of days, starting from a new station. -/
def runQ (γ : ℚ) (days : List (List (ObsQ p))) : MemoryQ p :=
  days.foldl (fun m hours => hours.foldl MemoryQ.learn (m.fade γ)) MemoryQ.empty

/-- Does `d` solve `(1 + S) d = b` exactly? -/
def solves (m : MemoryQ p) (d : Vector ℚ p) : Bool :=
  (List.finRange p).all fun i => d[i] + ((List.finRange p).map fun j => m.S[i][j] * d[j]).sum == m.b[i]

/-- Plain Gauss-Jordan elimination on `[1 + S | b]`. It is not proved: its result is checked by `solves`. -/
def eliminate (m : MemoryQ p) : Vector ℚ p := Id.run do
  let mut a : Array (Array ℚ) := Array.ofFn fun i : Fin p =>
    (Array.ofFn fun j : Fin p => m.S[i][j] + if i = j then 1 else 0).push m.b[i]
  for k in [0:p] do
    let pivot := (a[k]!)[k]!
    let row := (a[k]!).map fun x => x / pivot
    a := a.mapIdx fun i r => if i = k then row else r.mapIdx fun j x => x - r[k]! * row[j]!
  return Vector.ofFn fun i => (a[(i : ℕ)]!)[p]!

/-- The correction coefficients of a station, or nothing if the check fails. -/
def solve (m : MemoryQ p) : Option (Vector ℚ p) := if solves m (eliminate m) then some (eliminate m) else none

/-- Auxiliary: a new station is the same thing in both arithmetics. -/
lemma toReal_empty : (MemoryQ.empty : MemoryQ p).toReal = empty := by
  simp only [MemoryQ.toReal, MemoryQ.empty, empty]
  congr 1
  · ext i j; simp
  · ext i; simp

/-- Auxiliary: one day of forgetting is the same thing in both arithmetics. -/
lemma toReal_fade (γ : ℚ) (m : MemoryQ p) : (m.fade γ).toReal = m.toReal.fade γ := by
  simp only [MemoryQ.toReal, MemoryQ.fade, fade]
  congr 1
  · ext i j; simp
  · ext i; simp

/-- Auxiliary: learning one hour is the same thing in both arithmetics. -/
lemma toReal_learn (m : MemoryQ p) (o : ObsQ p) : (m.learn o).toReal = m.toReal.learn o.toReal := by
  simp only [MemoryQ.toReal, MemoryQ.learn, learn, ObsQ.toReal]
  congr 1
  · ext i j; simp [Matrix.vecMulVec_apply]
  · ext i; simp

/-- The program follows the definition of the memory step by step. -/
theorem runQ_correct (γ : ℚ) (days : List (List (ObsQ p))) :
    (runQ γ days).toReal = run (γ : ℝ) (days.map fun hours => hours.map ObsQ.toReal) := by
  rw [runQ, run, List.foldl_map, ← toReal_empty]
  refine (List.foldl_hom MemoryQ.toReal fun m hours => ?_).symm
  rw [day, ← toReal_fade, List.foldl_map]
  exact List.foldl_hom MemoryQ.toReal fun m o => (toReal_learn m o).symm

/-- Auxiliary: the Boolean check is the linear system `(1 + S) d = b` over the reals. -/
lemma mulVec_of_solves {m : MemoryQ p} {d : Vector ℚ p} (h : solves m d = true) :
    (1 + m.toReal.S).mulVec (fun i => (d[i] : ℝ)) = m.toReal.b := by
  ext i
  have hi := eq_of_beq (List.all_eq_true.1 h i (List.mem_finRange i))
  rw [← Fin.sum_univ_def] at hi
  rw [Matrix.add_mulVec, Matrix.one_mulVec]
  change (d[i] : ℝ) + ∑ j : Fin p, (m.S[i][j] : ℝ) * (d[j] : ℝ) = (m.b[i] : ℝ)
  exact_mod_cast hi

/-- **What the program returns is exactly the correction of the theory.** -/
theorem solve_correct {γ : ℚ} (hγ : 0 ≤ γ) {days : List (List (ObsQ p))} (hw : ∀ hours ∈ days, ∀ o ∈ hours, 0 ≤ o.weight)
    {d : Vector ℚ p} (h : solve (runQ γ days) = some d) (i : Fin p) :
    (d[i] : ℝ) = (run (γ : ℝ) (days.map fun hours => hours.map ObsQ.toReal)).coef i := by
  have hd : solves (runQ γ days) d = true := by
    unfold solve at h
    split_ifs at h with hs
    rwa [← Option.some.inj h]
  have hw' : NonnegWeights (days.map fun hours => hours.map ObsQ.toReal) := by
    simpa [NonnegWeights, ObsQ.toReal] using hw
  have := (system_posDef (Rat.cast_nonneg.2 hγ) hw').isUnit.invertible
  have hsys := mulVec_of_solves hd
  rw [runQ_correct] at hsys
  exact (congrFun (Matrix.inv_mulVec_eq_vec hsys.symm) i).symm

/-- One case in hundredths of a degree, as published. -/
structure CaseZ where
  old : ℤ
  new : ℤ
  obs : ℤ

noncomputable def CaseZ.toReal (k : CaseZ) : Evidence.Case := ⟨k.old, k.new, k.obs⟩

/-- Gain of one day; `c` is in hundredths of a degree. -/
def gainQ (c : ℚ) (day : List CaseZ) : ℚ :=
  ((day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum : ℤ) / day.length /
    max c (((day.map fun k => |k.old - k.new|).sum : ℤ) / day.length)

theorem gainQ_correct (c : ℚ) (day : List CaseZ) :
    (gainQ c day : ℝ) = Evidence.gain c (day.map CaseZ.toReal) := by
  simp [gainQ, Evidence.gain, Evidence.disagreement, CaseZ.toReal, Function.comp_def]

/-- Guaranteed total advantage at the 5 % level with bets of size 1/2, in units of `c`. The two constants are
rational upper bounds of `log 20` and of `price (1/2) = log 2 - 1/2`. -/
def certifiedGain (c : ℚ) (days : List (List CaseZ)) : ℚ :=
  (days.map (gainQ c)).sum - 2 * (3 + 1931471808 / 10000000000 * (days.map fun d => gainQ c d ^ 2).sum)

/-- Auxiliary: the first constant of `certifiedGain` is an upper bound of `log 20`. -/
lemma log_twenty_le : Real.log 20 ≤ 3 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  calc (20 : ℝ) ≤ 2.7182818283 ^ 3 := by norm_num
    _ ≤ Real.exp 1 ^ 3 := by gcongr; exact Real.exp_one_gt_d9.le
    _ = Real.exp 3 := by rw [← Real.exp_natCast_mul]; norm_num

/-- Auxiliary: the second constant of `certifiedGain` is an upper bound of `price (1/2)`. -/
lemma price_half_le : Evidence.price (1 / 2) ≤ 1931471808 / 10000000000 := by
  have h : Evidence.price (1 / 2) = Real.log 2 - 1 / 2 := by
    rw [Evidence.price, show (1 : ℝ) - 1 / 2 = 2⁻¹ by norm_num, Real.log_inv, neg_neg]
  linarith [Real.log_two_lt_d9]

/-- The rational program never promises more than the theorem allows. -/
theorem certifiedGain_le (c : ℚ) (day : ℕ → List CaseZ) (t : ℕ) :
    (certifiedGain c ((List.range t).map day) : ℝ) ≤
      Evidence.lowerBound (1 / 2) (1 / 20) (fun i => (gainQ c (day i) : ℝ)) t := by
  have hsq : 0 ≤ ∑ i ∈ range t, (gainQ c (day i) : ℝ) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hprice := mul_le_mul_of_nonneg_right price_half_le hsq
  have hsum (f : ℕ → ℝ) : ((List.range t).map f).sum = ∑ i ∈ range t, f i := rfl
  have hlog : Real.log (1 / (1 / 20)) ≤ 3 := by simpa using log_twenty_le
  simp only [certifiedGain, Evidence.lowerBound]
  push_cast
  simp only [List.map_map, Function.comp_def, Rat.cast_pow, hsum]
  linarith

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- **The number printed by the scoreboard is a guarantee.** With probability at least 95 %, at every time at once, the
true total advantage of the new model is larger than what the program prints. -/
theorem certifiedGain_valid [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {c : ℚ} (hc : 0 < c)
    (day : ℕ → Ω → List CaseZ) (hm : ∀ i, StronglyMeasurable[ℱ (i + 1)] fun ω => (gainQ c (day i ω) : ℝ)) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[fun ω => (gainQ c (day i ω) : ℝ) | ℱ i]) ω ≤
      (certifiedGain c ((List.range t).map fun i => day i ω) : ℝ)} ≤ ENNReal.ofReal (1 / 20) := by
  refine (measure_mono ?_).trans
    (Evidence.lowerBound_valid ℱ hm (fun i ω => ?_) one_half_pos one_half_lt_one (by norm_num))
  · rintro ω ⟨t, ht⟩
    exact ⟨t, ht.trans (certifiedGain_le c (fun i => day i ω) t)⟩
  · rw [gainQ_correct]
    exact Evidence.gain_bounded (by exact_mod_cast hc) _

end Exact

#print axioms Evidence.gain_bounded
#print axioms Evidence.exp_le_one_add
#print axioms Evidence.lowerBound_valid
#print axioms Evidence.false_promotion
#print axioms Exact.runQ_correct
#print axioms Exact.solve_correct
#print axioms Exact.gainQ_correct
#print axioms Exact.certifiedGain_le
#print axioms Exact.certifiedGain_valid

section Reader

/-!
Reads questions from the standard input and answers them with the exact programs of `Formal/Exact.lean`.
Run with `lake env lean --run Reference.lean`. Numbers are integers or fractions such as `-3/8`.

* `solve p γ days`, then for each day the number of hours, then for each hour `weight resid dir₁ … dirₚ`:
  prints the coefficients of the station, or `none`.
* `gain c days`, then for each day the number of cases, then for each case `old new obs` in hundredths of a degree:
  prints the total gain and the guaranteed total gain, in units of `c`.
-/

open Exact

/-- Reads the tokens one by one. -/
abbrev Reader := StateT (List String) (Except String)

def word : Reader String := do
  match ← get with
  | [] => throw "unexpected end of input"
  | w :: rest => set rest; return w

def int : Reader Int := do
  let w ← word
  match w.toInt? with
  | some i => return i
  | none => throw s!"not an integer: {w}"

def nat : Reader Nat := return (← int).toNat

def rat : Reader Rat := do
  let w ← word
  match w.splitOn "/" with
  | [a] => match a.toInt? with
    | some i => return i
    | none => throw s!"not a number: {w}"
  | [a, b] => match a.toInt?, b.toNat? with
    | some i, some n => return mkRat i n
    | _, _ => throw s!"not a number: {w}"
  | _ => throw s!"not a number: {w}"

def times {α : Type} (n : Nat) (r : Reader α) : Reader (List α) := (List.range n).mapM fun _ => r

def vector (p : Nat) : Reader (Vector Rat p) := do
  let a := (← times p rat).toArray
  return Vector.ofFn fun i => a[(i : Nat)]!

def hour (p : Nat) : Reader (ObsQ p) := do
  let weight ← rat
  let resid ← rat
  return ⟨← vector p, weight, resid⟩

def answer : Reader String := do
  match ← word with
  | "solve" =>
    let p ← nat
    let γ ← rat
    let days ← times (← nat) (do times (← nat) (hour p))
    match solve (runQ γ days) with
    | some d => return " ".intercalate (d.toList.map fun q => s!"{q.num}/{q.den}")
    | none => return "none"
  | "gain" =>
    let c ← rat
    let days ← times (← nat) (do times (← nat) (do return (⟨← int, ← int, ← int⟩ : CaseZ)))
    let total := (days.map (gainQ c)).sum
    let sure := certifiedGain c days
    return s!"{total.num}/{total.den} {sure.num}/{sure.den}"
  | w => throw s!"unknown question: {w}"

partial def answers : Reader (List String) := do
  if (← get).isEmpty then return [] else return (← answer) :: (← answers)

def mainCopy : IO UInt32 := do
  let text ← (← IO.getStdin).readToEnd
  match answers.run (text.split Char.isWhitespace |>.toList.map (·.toString) |>.filter (· ≠ "")) with
  | .ok (lines, _) => lines.forM IO.println; return 0
  | .error e => IO.eprintln e; return 1

#eval show IO Unit from do
  let days : List (List (ObsQ 1)) := [[], [⟨⟨#[(-7/3 : ℚ)], rfl⟩, (4/3 : ℚ), (-2/3 : ℚ)⟩, ⟨⟨#[(5/7 : ℚ)], rfl⟩, (3 : ℚ), (-9/4 : ℚ)⟩], [⟨⟨#[(-3/5 : ℚ)], rfl⟩, (7/2 : ℚ), (9/7 : ℚ)⟩, ⟨⟨#[(1/2 : ℚ)], rfl⟩, (1 : ℚ), (1/2 : ℚ)⟩, ⟨⟨#[(-4/7 : ℚ)], rfl⟩, (3/4 : ℚ), (-9/5 : ℚ)⟩]]
  IO.println s!"direct 0 {match solve (runQ (51/100 : ℚ) days) with | some d => " ".intercalate (d.toList.map fun (q : ℚ) => s!"{q.num}/{q.den}") | none => "none"}"
#eval show IO Unit from do
  let days : List (List (ObsQ 2)) := [[⟨⟨#[(7/3 : ℚ), (-4/7 : ℚ)], rfl⟩, (3 : ℚ), (6/5 : ℚ)⟩], [], [⟨⟨#[(0 : ℚ), (1 : ℚ)], rfl⟩, (7 : ℚ), (1/5 : ℚ)⟩, ⟨⟨#[(2/7 : ℚ), (2 : ℚ)], rfl⟩, (2 : ℚ), (0 : ℚ)⟩, ⟨⟨#[(3 : ℚ), (7 : ℚ)], rfl⟩, (1/2 : ℚ), (-5 : ℚ)⟩]]
  IO.println s!"direct 1 {match solve (runQ (29/50 : ℚ) days) with | some d => " ".intercalate (d.toList.map fun (q : ℚ) => s!"{q.num}/{q.den}") | none => "none"}"
#eval show IO Unit from do
  let days : List (List (ObsQ 3)) := [[⟨⟨#[(1 : ℚ), (4/3 : ℚ), (-3/7 : ℚ)], rfl⟩, (8/5 : ℚ), (4/3 : ℚ)⟩, ⟨⟨#[(3/2 : ℚ), (-9/4 : ℚ), (-1/6 : ℚ)], rfl⟩, (7/2 : ℚ), (9/7 : ℚ)⟩, ⟨⟨#[(3/7 : ℚ), (0 : ℚ), (1 : ℚ)], rfl⟩, (1 : ℚ), (-4/5 : ℚ)⟩], []]
  IO.println s!"direct 2 {match solve (runQ (7/20 : ℚ) days) with | some d => " ".intercalate (d.toList.map fun (q : ℚ) => s!"{q.num}/{q.den}") | none => "none"}"
#eval show IO Unit from do
  let days : List (List (ObsQ 3)) := [[⟨⟨#[(-1 : ℚ), (-5/3 : ℚ), (7 : ℚ)], rfl⟩, (5/7 : ℚ), (-7/6 : ℚ)⟩], [⟨⟨#[(9 : ℚ), (1/3 : ℚ), (1/7 : ℚ)], rfl⟩, (1/3 : ℚ), (5 : ℚ)⟩, ⟨⟨#[(-3/7 : ℚ), (8/7 : ℚ), (9 : ℚ)], rfl⟩, (1/7 : ℚ), (3/5 : ℚ)⟩, ⟨⟨#[(1/5 : ℚ), (1/3 : ℚ), (4/7 : ℚ)], rfl⟩, (2/5 : ℚ), (5/4 : ℚ)⟩, ⟨⟨#[(3/2 : ℚ), (5/7 : ℚ), (7/3 : ℚ)], rfl⟩, (1/2 : ℚ), (2 : ℚ)⟩], [], [⟨⟨#[(-3 : ℚ), (-7/6 : ℚ), (-2 : ℚ)], rfl⟩, (3/2 : ℚ), (2/3 : ℚ)⟩]]
  IO.println s!"direct 3 {match solve (runQ (13/25 : ℚ) days) with | some d => " ".intercalate (d.toList.map fun (q : ℚ) => s!"{q.num}/{q.den}") | none => "none"}"
#eval show IO Unit from do
  let days : List (List (ObsQ 2)) := [[⟨⟨#[(-9/2 : ℚ), (-1 : ℚ)], rfl⟩, (9/5 : ℚ), (3/7 : ℚ)⟩, ⟨⟨#[(8/7 : ℚ), (6/7 : ℚ)], rfl⟩, (7 : ℚ), (-6/5 : ℚ)⟩, ⟨⟨#[(-1/3 : ℚ), (8/5 : ℚ)], rfl⟩, (5/2 : ℚ), (1/4 : ℚ)⟩], [⟨⟨#[(6 : ℚ), (-1/6 : ℚ)], rfl⟩, (6 : ℚ), (-9/4 : ℚ)⟩, ⟨⟨#[(-6 : ℚ), (1/7 : ℚ)], rfl⟩, (3/2 : ℚ), (4/3 : ℚ)⟩, ⟨⟨#[(-6/7 : ℚ), (-5/6 : ℚ)], rfl⟩, (3/4 : ℚ), (-1 : ℚ)⟩, ⟨⟨#[(2/3 : ℚ), (3/4 : ℚ)], rfl⟩, (3 : ℚ), (1/3 : ℚ)⟩], [⟨⟨#[(2/3 : ℚ), (-1/2 : ℚ)], rfl⟩, (0 : ℚ), (9 : ℚ)⟩], [], [⟨⟨#[(4/7 : ℚ), (3/2 : ℚ)], rfl⟩, (4/5 : ℚ), (-7/5 : ℚ)⟩]]
  IO.println s!"direct 4 {match solve (runQ (47/100 : ℚ) days) with | some d => " ".intercalate (d.toList.map fun (q : ℚ) => s!"{q.num}/{q.den}") | none => "none"}"
#eval show IO Unit from do
  let days : List (List CaseZ) := [[⟨2130, 2100, 2085⟩, ⟨1990, 2010, 2015⟩], [⟨1500, 1500, 1420⟩], [], [⟨-120, -80, -95⟩, ⟨300, 310, 250⟩, ⟨0, 5, 3⟩]]
  let g := certifiedGain (50 : ℚ) days
  let s := (days.map (gainQ (50 : ℚ))).sum
  IO.println s!"directgain 0 {s.num}/{s.den} {g.num}/{g.den}"
#eval show IO Unit from do
  let days : List (List CaseZ) := []
  let g := certifiedGain (50 : ℚ) days
  let s := (days.map (gainQ (50 : ℚ))).sum
  IO.println s!"directgain 1 {s.num}/{s.den} {g.num}/{g.den}"
#eval show IO Unit from do
  let days : List (List CaseZ) := [[⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 100, 100⟩], [⟨0, 10000, 0⟩], [⟨0, 10000, 0⟩], [⟨0, 10000, 0⟩]]
  let g := certifiedGain (100 : ℚ) days
  let s := (days.map (gainQ (100 : ℚ))).sum
  IO.println s!"directgain 2 {s.num}/{s.den} {g.num}/{g.den}"
#eval show IO Unit from do
  let days : List (List CaseZ) := [[⟨0, 0, 7⟩], [⟨1, 0, 0⟩], [⟨0, 1, 0⟩]]
  let g := certifiedGain (1/3 : ℚ) days
  let s := (days.map (gainQ (1/3 : ℚ))).sum
  IO.println s!"directgain 3 {s.num}/{s.den} {g.num}/{g.den}"
#eval show IO Unit from do
  let days : List (List CaseZ) := [[⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩], [⟨0, 50, 50⟩]]
  let g := certifiedGain (50 : ℚ) days
  let s := (days.map (gainQ (50 : ℚ))).sum
  IO.println s!"directgain 4 {s.num}/{s.den} {g.num}/{g.den}"
def questions : List String := [
  "solve 1 51/100 3 0 2 4/3 -2/3 -7/3 3/1 -9/4 5/7 3 7/2 9/7 -3/5 1/1 1/2 1/2 3/4 -9/5 -4/7",
  "solve 2 29/50 3 1 3/1 6/5 7/3 -4/7 0 3 7/1 1/5 0/1 1/1 2/1 0/1 2/7 2/1 1/2 -5/1 3/1 7/1",
  "solve 3 7/20 2 3 8/5 4/3 1/1 4/3 -3/7 7/2 9/7 3/2 -9/4 -1/6 1/1 -4/5 3/7 0/1 1/1 0",
  "solve 3 13/25 4 1 5/7 -7/6 -1/1 -5/3 7/1 4 1/3 5/1 9/1 1/3 1/7 1/7 3/5 -3/7 8/7 9/1 2/5 5/4 1/5 1/3 4/7 1/2 2/1 3/2 5/7 7/3 0 1 3/2 2/3 -3/1 -7/6 -2/1",
  "solve 2 47/100 5 3 9/5 3/7 -9/2 -1/1 7/1 -6/5 8/7 6/7 5/2 1/4 -1/3 8/5 4 6/1 -9/4 6/1 -1/6 3/2 4/3 -6/1 1/7 3/4 -1/1 -6/7 -5/6 3/1 1/3 2/3 3/4 1 0/1 9/1 2/3 -1/2 0 1 4/5 -7/5 4/7 3/2",
  "solve 2 97/100 0",
  "solve 3 1/2 3 0 0 0",
  "solve 2 1/1 4 1 1/1 3/1 1/1 1/1 1 1/1 3/1 1/1 1/1 1 1/1 3/1 1/1 1/1 1 1/1 3/1 1/1 1/1",
  "solve 2 0/1 2 1 1/1 3/1 1/1 1/1 1 2/1 -1/1 0/1 5/1",
  "solve 2 9/10 1 1 0/1 3/1 1/1 1/1",
  "solve 3 9/10 1 5 1/1 0/1 1/1 2/1 -1/1 1/1 1/1 1/1 2/1 -1/1 1/1 2/1 1/1 2/1 -1/1 1/1 3/1 1/1 2/1 -1/1 1/1 4/1 1/1 2/1 -1/1",
  "solve 3 99/100 1 2 1000000000/1 1/7 1/1 2/1 -1/1 1/1000000000 5/1 0/1 0/1 1/1",
  "solve 0 1/2 1 1 1/1 1/1",
  "solve 1 3/2 3 1 1/1 1/1 1/1 1 1/1 1/1 1/1 1 1/1 1/1 1/1",
  "solve 3 9/50 3 3 4/3 1/18 5/7 -5/4 -16/17 1/2 -26/7 -7/13 5/4 4/11 28/3 20/17 -3/17 5/1 -6/17 2 26/9 -13/17 3/5 23/17 26/15 12/7 0/1 -29/13 -16/19 -23/6 2 1/13 22/1 -1/1 -3/7 -7/17 15/1 5/1 3/11 4/1 -2/3",
  "solve 1 1/50 3 2 11/10 22/15 -6/11 7/6 -8/3 -15/11 2 19/20 -17/11 12/13 29/6 14/5 1/8 2 27/2 -1/1 9/11 6/1 5/4 21/5",
  "solve 4 33/100 0",
  "solve 2 19/25 4 2 4/3 3/16 -8/1 1/1 3/2 23/1 -14/1 1/2 0 2 4/1 -11/4 10/17 -1/7 1/1 7/18 26/19 3/2 0",
  "solve 5 13/25 3 1 5/4 -26/15 -5/1 -6/1 -8/1 -15/11 7/2 0 1 11/14 -24/5 -21/1 -3/2 0/1 13/4 -21/13",
  "solve 5 19/25 0",
  "solve 2 13/50 3 3 3/2 -14/15 -4/17 25/2 29/10 -4/3 7/18 13/3 9/7 -2/7 25/14 11/6 0 0",
  "solve 1 7/20 2 1 6/1 23/17 -23/19 1 0/1 11/13 29/3",
  "solve 4 1/2 3 3 21/5 8/9 -13/5 23/1 4/1 19/11 4/5 8/9 16/9 -2/3 21/13 19/17 7/4 1/7 -7/6 3/20 3/4 -2/1 0 1 15/11 5/1 29/10 -17/9 10/7 -18/1",
  "solve 3 29/100 2 2 1/1 -13/18 -8/5 -3/1 28/15 13/5 -4/15 -1/6 28/17 1/17 2 7/1 -7/10 -4/3 -1/2 14/15 5/2 29/13 1/1 8/3 -7/15",
  "solve 5 21/100 2 0 2 4/3 21/5 5/1 -23/10 26/15 19/12 27/10 23/15 7/12 -17/19 -3/2 5/3 11/12 -5/2",
  "solve 1 9/25 4 0 2 10/7 12/13 3/7 7/3 15/1 3/7 1 3/5 -5/3 2/1 0",
  "solve 4 41/50 2 2 11/14 18/1 -20/1 -7/2 2/1 2/1 27/2 19/1 1/3 -19/17 -3/17 -2/15 1 5/3 -9/4 26/9 1/1 3/17 -17/18",
  "solve 1 1/100 2 3 3/1 -30/19 0/1 5/18 11/3 -11/4 3/2 -5/12 -27/2 3 0/1 2/3 -11/5 1/16 -29/2 -19/13 0/1 24/1 1/4",
  "solve 1 11/25 0",
  "solve 4 1/1 1 0",
  "solve 4 41/50 3 0 3 19/6 -7/11 -15/8 13/4 23/11 6/7 0/1 27/20 13/6 5/3 2/9 8/11 17/14 -7/5 4/3 -27/8 -5/18 -25/6 1 11/4 30/1 2/1 9/14 7/3 -14/5",
  "solve 1 7/20 2 1 1/1 7/19 11/3 0",
  "solve 4 71/100 1 1 3/4 3/2 3/1 3/4 -16/5 -12/11",
  "solve 5 51/100 1 2 21/13 21/10 24/1 9/4 1/13 11/4 -1/1 17/18 3/13 -12/1 -5/2 13/16 7/8 5/7",
  "solve 2 23/50 0",
  "solve 1 47/50 1 2 12/17 -21/2 -2/1 19/20 23/14 -16/1",
  "solve 5 19/100 4 2 1/9 13/8 21/8 4/1 -4/3 -9/1 -27/10 21/16 -17/13 26/9 -3/8 7/11 11/10 -13/4 3 5/6 -4/7 20/19 25/12 21/17 1/4 -2/3 16/9 13/6 -13/4 3/2 3/13 17/5 -28/19 1/3 -11/5 -2/1 -21/13 5/9 27/17 2/3 3 7/3 -1/2 1/1 2/17 8/7 -29/3 -29/6 13/15 -3/11 27/13 -29/15 3/10 4/3 13/5 21/19 -1/18 14/17 19/11 29/1 -13/7 5/1 0",
  "solve 4 11/25 2 2 23/4 7/20 -4/3 -8/3 3/2 -15/4 2/3 4/9 -3/5 -12/17 -19/13 3/1 2 29/8 5/3 -11/9 -7/4 2/9 1/8 12/5 2/3 30/17 14/1 -13/9 -13/8",
  "solve 1 11/50 3 3 23/19 0/1 14/1 26/5 11/1 -12/11 3/1 -5/3 27/17 0 1 3/17 -19/7 7/19",
  "solve 5 1/100 2 1 1/3 -3/14 28/13 -21/16 -1/2 -3/10 -4/1 0",
  "solve 2 4/25 1 1 1/7 1/1 18/7 7/10",
  "solve 3 9/50 0",
  "solve 2 0/1 0",
  "solve 1 6/25 3 2 1/3 3/13 -25/3 30/1 23/10 -1/16 2 1/1 13/14 7/2 25/17 11/18 22/7 0",
  "solve 4 23/25 1 0",
  "solve 2 51/100 1 2 9/11 21/11 -22/1 -4/7 17/16 -17/1 -25/7 23/16",
  "solve 1 37/100 3 2 5/2 1/16 1/1 7/17 -4/5 -11/17 2 5/4 -5/1 -4/19 30/7 -17/6 -11/16 1 20/7 -29/17 15/13",
  "solve 4 7/10 0",
  "solve 3 37/50 3 3 2/1 -11/14 -14/5 13/1 3/4 19/9 -1/7 -7/5 -16/17 -11/18 23/9 -7/4 28/19 -29/9 1/1 0 0",
  "solve 4 27/50 4 0 0 1 1/5 -7/6 3/5 4/13 29/13 11/9 0",
  "solve 1 13/25 1 3 8/1 -14/1 8/11 25/7 -8/3 29/18 2/1 19/14 7/10",
  "solve 3 41/100 0",
  "solve 4 13/25 2 0 0",
  "solve 4 29/50 2 1 1/2 2/3 6/1 21/11 15/14 12/13 3 23/19 21/13 -24/13 -27/5 7/2 -9/8 0/1 -8/1 4/7 -9/8 21/2 20/7 4/3 -13/3 -4/9 23/19 0/1 -28/19",
  "solve 4 27/100 3 0 0 1 3/14 -5/1 7/4 -7/3 -25/11 5/2",
  "solve 1 27/50 3 1 15/13 -15/7 7/5 3 7/11 23/20 5/2 19/5 -5/6 23/1 23/13 -1/2 12/13 2 3/1 25/12 25/8 21/11 5/1 1/2",
  "solve 3 0/1 0",
  "solve 2 49/100 0",
  "solve 4 33/50 1 1 13/9 29/14 -9/5 15/8 -20/19 2/15",
  "solve 2 31/100 2 3 3/2 13/5 0/1 13/9 14/17 -8/5 -1/13 1/6 27/14 14/9 2/9 23/4 3 23/16 -7/1 30/11 14/9 3/19 -11/8 1/1 -11/14 11/5 2/1 -21/19 20/19",
  "solve 3 47/100 0",
  "solve 1 11/100 0",
  "solve 4 57/100 1 2 13/14 -1/4 8/13 15/8 -22/9 6/13 17/3 2/7 -1/4 -2/1 -9/7 4/3",
  "solve 5 89/100 1 1 8/13 -19/8 4/19 13/17 -1/6 7/5 17/18",
  "solve 4 41/100 0",
  "solve 5 29/50 1 2 4/3 21/5 -13/10 23/10 -7/10 9/4 -1/3 28/3 19/2 -17/11 -3/4 -28/13 -6/5 12/17",
  "solve 5 7/10 1 1 5/2 -1/10 -5/2 14/15 -9/4 5/9 -2/1",
  "solve 5 1/4 0",
  "solve 1 47/100 4 1 6/1 3/8 2/13 1 17/18 24/13 -7/3 0 2 5/2 -19/2 -2/1 4/5 13/6 7/4",
  "solve 3 41/50 1 3 3/13 7/6 -13/10 7/12 -5/1 16/9 -2/9 -5/6 -23/9 4/19 1/2 -1/6 -11/7 -20/17 11/4",
  "solve 1 2/25 3 1 26/5 3/1 13/7 2 30/19 14/9 19/16 5/2 7/2 22/15 0",
  "solve 5 33/50 2 2 5/13 -15/7 2/5 -5/9 -10/1 -25/18 -5/2 1/1 11/18 -1/1 -5/14 -3/1 10/9 7/19 0",
  "solve 2 81/100 0",
  "solve 1 3/20 4 1 21/20 17/10 2/3 3 30/7 -1/1 -3/2 5/9 2/7 3/8 2/7 -14/9 11/2 3 29/15 -7/11 5/8 22/1 9/8 -13/5 3/1 23/1 17/4 2 5/3 -7/5 19/17 1/6 30/1 -28/3",
  "gain 50/1 4 2 2130 2100 2085 1990 2010 2015 1 1500 1500 1420 0 3 -120 -80 -95 300 310 250 0 5 3",
  "gain 50/1 0",
  "gain 100/1 30 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 100 100 1 0 10000 0 1 0 10000 0 1 0 10000 0",
  "gain 1/3 3 1 0 0 7 1 1 0 0 1 0 1 0",
  "gain 50/1 12 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50 1 0 50 50",
  "gain 39/2 20 0 0 6 8 -48 -14 14 -53 56 4 -33 -56 -49 -5 -7 -52 -30 -49 10 -6 -53 6 12 -45 -32 20 20 14 -53 13 14 -10 -54 -32 -55 11 49 -43 -23 -7 1 9 -45 13 2 11 44 27 -37 -47 14 4 21 -36 -13 -48 10 31 -52 12 -53 19 -34 3 5 8 -6 39 -20 -1 14 58 -2 -14 -22 -29 41 -37 29 39 1 -50 13 -22 4 3 52 -17 33 -3 -24 17 -51 -45 5 -7 -39 6 -17 -41 59 2 -7 -55 25 -51 37 11 13 41 52 44 -20 -17 28 -16 4 3 14 42 -2 -52 47 -49 60 -26 0 29 25 0 0 5 29 -21 22 13 27 45 -3 -24 31 -11 53 25 -16 -58 60 3 -15 -39 18 -46 3 -53 -33 38 -24 1 34 -29 -10 3 57 51 3 -50 -39 -3 -9 10 -25 1 44 -5 50 4 -25 30 -7 -15 27 53 -12 -31 -41 -50 -38 -41",
  "gain 169/1 0",
  "gain 151/1 8 2 -60 -42 -7 8 -13 18 4 -20 -44 28 49 5 19 23 26 34 -54 -2 55 6 39 51 27 42 11 -10 -10 -9 -10 -47 1 21 -9 -53 -36 -52 -34 -4 1 -46 -17 16 0 0 0 4 -41 8 -48 -14 18 -57 -51 51 -34 18 -12 -41",
  "gain 65/2 19 2 85 -275 -282 99 77 91 3 -81 -313 -253 -296 367 -50 358 -129 90 6 308 -235 128 -377 -190 140 -30 -250 306 156 -373 376 140 -95 258 -307 312 -133 4 -25 -229 -36 390 -172 145 154 397 114 -63 251 -172 4 376 -201 -155 10 357 -168 -196 130 104 -36 348 -371 0 6 -114 83 -135 -202 309 219 -48 57 340 -43 -27 -318 -175 -296 -168 81 -199 -55 1 94 239 224 6 -399 90 268 -48 258 -314 276 -278 -3 328 368 -196 89 -218 44 251 -60 -312 6 339 5 74 11 361 -314 342 -238 -226 -270 -372 -246 204 76 271 -251 226 210 3 273 -42 -241 161 161 -266 -379 -386 343 5 -295 139 367 -258 44 -201 -184 -372 -143 -183 -101 113 -154 382 200 2 -135 157 29 -266 -338 357 2 69 278 197 129 30 113 1 144 -245 136 4 -381 50 395 -213 223 -396 394 -247 -224 -256 84 233 5 -277 169 -337 -67 298 130 143 168 94 395 -292 173 -342 -146 -205 2 -357 390 -300 119 63 175 0",
  "gain 57/1 19 4 4 3 -2 -1 2 3 3 2 3 -2 3 -1 4 -2 2 -3 1 -4 1 2 0 -4 5 -2 1 0 1 5 -1 -4 6 -3 5 5 0 -3 -1 -3 2 -2 -4 1 2 -3 5 -2 -3 1 3 3 0 1 -2 0 0 -4 0 -5 0 4 2 2 -5 1 0 3 4 -1 3 -4 -4 -2 0 0 2 -1 -5 -3 -1 -3 1 6 5 -1 1 -3 3 3 4 2 0 -4 -1 -5 -3 1 -4 -1 -5 5 0 6 -1 -4 4 -2 -4 -1 -4 2 -5 0 3 1 -1 4 -3 -5 3 -2 0 1 -1 -5 -3 1 -1 5 -1 4 -2 -1 2 3 5 -3 -1 0 -5 -1 -5 -5 0 5 3 3 -2 3 2 -2 2 -4 5 5 1 5 2 3 1",
  "gain 79/3 6 1 -50 -197 323 5 251 -257 14 -45 -345 -268 -386 -328 240 358 -139 41 -233 -344 -314 5 -10 118 286 -112 213 -152 309 -100 -354 70 -211 -239 -125 56 -397 2 -28 -64 160 -69 -150 -365 2 -177 -35 -213 -399 -57 -10 0",
  "gain 24/1 20 1 -29 4 39 0 0 2 44 -49 -42 -9 15 -55 3 -58 -22 -22 20 -31 -50 14 7 49 6 -41 24 54 31 40 52 16 -11 37 -19 32 3 -41 -24 32 19 22 -42 0 6 46 31 54 5 20 -6 33 29 43 4 -43 56 7 36 4 12 46 44 6 -58 45 27 14 42 54 31 27 28 22 -31 -50 -57 -55 -43 21 -14 -47 3 46 -3 11 -54 20 -58 20 8 27 1 2 -27 -60 3 42 -52 35 59 4 54 8 -49 24 4 -52 35 34 0 -28 43 -51 48 -27 -30 33 36 1 -31 34 23 3 3 48 -12 -51 1 56 27 -24 38 0 4 20 22 -35 -51 16 -42 -18 -28 23 35 28 -22 4 12 -43 -59 1 -53 2 -26 26 -48 28 -33 26 3 -23 30 6 -24 -1 -1 -1 38 -45 4 -35 -21 -50 59 0 -58 -23 -2 -51 44 4 -3",
  "gain 100/1 6 0 4 -49 -42 35 7 -27 -14 -44 17 44 20 5 -25 0 5 -14 -31 3 54 52 2 -10 -57 -40 -60 2 27 -3 -9 -22 5 -42 -7 -16 -12 -20 -45 47 -18 -60 -19 36 -17 47 -10 -45 1 31 -59 55",
  "gain 75/2 11 0 3 -1 203 -322 -31 38 373 -119 -351 -113 0 0 6 277 -108 250 -248 -145 -128 46 123 -77 -206 391 -18 38 -371 379 246 9 167 4 -192 336 -318 -350 349 20 61 229 370 -259 259 -107 3 -350 163 -270 -226 83 24 -49 -112 -96 2 356 356 268 -134 15 271 1 -92 94 170 5 3 -278 -229 258 -235 -324 -188 112 109 163 -175 63 -60 377 60 3 -258 160 -203 -151 -308 -222 -50 169 -307",
  "gain 31/1 8 6 12 -35 53 -58 35 51 -8 -11 -8 35 7 -34 -12 -26 -17 36 -53 3 2 13 -14 -44 27 4 7 5 41 50 48 -33 -49 -26 54 -29 -11 -9 22 -3 -5 -21 48 6 51 -58 -44 -56 -6 30 37 54 42 0 15 2 -60 -51 -10 59 58 58 6 7 49 -1 -3 -29 40 -47 -32 -41 -41 6 27 -47 60 45 32 29 22 6 37 54 -2 -50 10 39 -55 -60 40 -44 -31 12 57 -56 22 31 -22 -44 5 -28 7 21 -5 29 37 -46 -48 -51 -22 7 60 14 -36 -11 2 -32 41 16 -60 -59 8",
  "gain 59/1 10 5 47 53 -29 0 7 -30 10 -29 -57 -8 30 23 -21 -53 -58 1 3 53 26 5 -7 -50 -28 -31 25 -6 58 -13 -31 3 -56 29 -17 31 -7 2 27 -10 -35 -60 42 -23 5 48 4 -52 -34 3 -35 -21 38 44 -36 -31 -1 -32 -27 37 2 -47 19 3 18 -37 54 1 2 -7 56 5 -53 16 -42 58 -10 -54 -33 -57 16 -42 -7 -54 30 -53 -37 3 -3 54 31 53 -20 33 -46 -50 59 1 -18 -36 -37",
  "gain 45/1 14 0 2 280 342 -13 -18 -61 53 1 -289 -398 -320 2 -318 -41 30 -274 174 377 1 -11 -35 387 6 -84 42 -311 -350 322 84 -200 -19 154 57 -203 -69 -28 355 85 -369 246 20 1 240 385 14 0 3 -365 75 -336 -337 -137 -201 365 -336 220 2 -29 -122 -57 231 -356 -132 5 333 306 -76 -118 -96 -397 338 373 209 249 -334 -376 -161 -291 86 5 76 394 -5 -143 40 105 -265 108 -213 -392 356 -90 308 391 -246 4 -159 -65 -73 71 -30 210 -320 124 -198 1 370 -237 1 17 -334 265",
  "gain 124/3 17 2 -3 1 -4 -4 -1 4 0 1 -4 1 2 5 2 -3 -2 -3 1 2 4 5 -2 3 5 -4 -1 -1 -1 4 -1 0 -1 -1 -2 2 -2 -3 -2 -2 -3 -1 4 -2 0 -4 1 -1 -2 3 3 -2 5 -4 5 3 -5 -4 -5 2 -2 2 0 -5 -1 1 -4 -5 -2 4 4 -2 -4 0 3 -3 2 4 -1 5 -5 -4 5 4 4 0 -2 -5 0 0 -3 -5 -2 -1 -5 4 5 -2 6 -5 0 1 5 0 -3 4 -1 -4 -2 -5 2 3 2 -4 1 -4 1 5 3 -3 5 3 -4 5 -3 1 -1 1 -1 5 -1 1 -5 2 4 0 1 1 -5 0 5 -2 1 1 -2 -5 1 -3 1 -4 -4 1 4 0 2 -3 1 -5 -5 3 1 5 1 -4 4 4 0 3 -3 -3 0 -1 -3 3 -3 -4 -4",
  "gain 126/1 9 1 47 60 -55 3 -20 -54 17 58 21 -11 -49 55 31 4 28 45 54 -40 21 40 49 -32 19 -9 18 48 1 46 0 -37 4 -33 -55 -9 60 6 -40 -11 -15 -45 -41 -29 32 6 54 -36 -55 53 11 47 36 26 -56 25 47 -19 -45 -11 16 -2 10 48 5 39 -21 23 -7 -21 14 -29 -6 -11 24 -13 -3 4 -4 -38 0 0",
  "gain 63/1 7 3 381 233 398 69 -217 84 9 -291 -332 1 -33 40 -26 0 6 52 116 122 272 -359 -359 251 -267 -316 351 -79 396 337 123 -319 -345 370 116 3 268 -261 -374 -333 228 349 309 -288 -202 1 103 -106 -231 5 338 -174 -333 -41 225 374 -142 -238 -69 228 -119 67 -253 -140 114",
  "gain 18/1 8 4 4 -30 -20 -13 -56 -35 -37 -9 -40 21 59 -25 5 -19 54 -12 -39 41 40 -27 -46 38 7 -54 21 49 -14 51 3 11 6 14 28 52 54 -47 -28 8 5 49 -10 34 42 -13 -27 -12 -13 13 -42 -14 -18 37 -50 -4 1 -38 18 35 0 2 44 6 -28 -21 21 51 4 58 24 54 -20 33 -60 35 -56 -32 -41 -23 18",
  "gain 111/2 16 2 -352 -265 100 -168 227 268 0 0 0 0 4 -37 -89 -292 135 -35 146 -171 23 197 -92 203 -264 1 -25 238 86 1 -263 -386 -151 5 -248 61 -302 -335 253 -252 281 400 -124 11 -130 -389 -343 260 175 2 208 261 192 54 216 130 5 104 -146 -231 -400 -355 -337 144 -375 15 -210 -157 -237 -341 397 -293 0 4 164 272 -199 -255 23 -196 130 222 258 119 263 256 3 227 -222 120 -84 -335 -93 240 -351 341 6 89 332 151 -394 -16 47 363 76 -318 359 271 63 -221 -169 -293 -133 -163 259 0",
  "gain 86/3 22 6 -1 -5 -1 5 3 5 1 5 3 -1 -1 5 -2 -4 3 -5 -3 -1 1 -2 -3 0 1 1 0 4 1 1 5 5 6 3 2 2 3 -5 -5 1 -2 4 -1 -2 1 4 4 -4 4 -3 -3 0 0 0 0 4 -3 0 -3 -5 -5 -5 -3 5 5 -5 -4 -5 0 6 4 0 -2 3 5 -4 1 -4 -2 -2 -2 -4 -5 -5 5 -4 5 5 2 2 -4 -3 -4 5 -2 2 0 0 1 -1 -5 0 2 -1 -5 0 0 4 3 3 -1 4 -5 1 -5 1 3 -4 0 3 -5 3 4 -2 -4 4 -1 -3 1 0 4 -2 -1 -5 -5 0 2 -4 2 -3 2 4 0 6 3 -1 4 -3 -1 -2 -2 2 -3 -4 5 -4 2 3 -4 5 0 0 0 3 1 -4 1 5 -5 0 -2 -1 -1",
  "gain 140/3 5 3 53 20 -31 60 -2 -44 8 16 36 5 36 17 22 -56 -16 14 -19 6 -41 51 47 -3 24 10 34 2 -39 -1 -4 28 38 -28 4 -31 -44 -18 -1 22 53 29 -30 4 -36 -26 -22 6 30 45 47 19 -41 32 -41 -29 32 -19 17 6 -16 -40 -30 -19 -36 -27",
  "gain 27/1 21 0 1 -7 -246 -249 6 -91 350 -96 45 -120 -200 -289 253 -291 -113 -189 -3 75 -366 -388 8 47 310 1 112 247 -97 3 -378 -255 -137 218 355 14 -395 358 -152 6 40 317 187 201 367 262 31 -166 283 339 268 392 257 316 197 -166 295 -215 5 -273 64 42 -80 -134 243 317 -300 29 -152 9 330 329 244 -240 2 33 94 66 -380 236 19 4 291 276 -213 270 -65 396 -390 -2 101 -292 -361 -143 4 -177 -236 333 400 -196 131 -44 -297 188 67 154 -191 5 87 124 -384 254 -22 134 -49 20 359 67 -185 300 -212 1 126 6 -275 346 228 -36 252 -343 -142 -120 -9 9 -338 -387 -324 28 30 243 315 291 2 194 -129 -289 -171 -90 359 3 139 -176 1 73 -183 -232 -268 395 -330 6 249 -203 80 257 175 338 -169 -251 -39 282 254 23 79 -99 378 161 265 -272 6 80 -37 -165 -127 321 -15 303 -141 36 295 -210 93 -398 339 -113 -34 -150 270 2 -72 91 96 38 238 252 0 5 -29 -244 -90 -6 -342 -313 178 -68 -257 143 -47 248 196 -385 273 0 1 -327 271 -100",
  "gain 156/1 18 1 49 -31 -37 6 -3 -16 40 -41 -34 55 -9 41 8 -39 18 54 28 17 40 -49 25 55 4 40 21 47 -22 -35 3 28 -33 7 -50 34 47 3 25 52 -46 11 -45 -27 -7 -31 45 1 0 3 11 0 3 -1 55 -42 29 2 -29 3 -39 9 4 50 34 -60 -40 47 -19 -1 29 12 3 25 -23 6 -1 -13 -6 -7 26 -51 -37 21 -14 21 22 -57 -58 18 -55 27 34 59 2 43 -48 5 1 2 36 1 -56 -33 31 3 20 -44 -17 -48 50 24 -14 -17 0 6 7 10 38 56 -34 -24 -5 -17 -6 -28 10 -54 45 -23 -23 -15 45 3 3 -18 4 -26 51 4 -16 -34 23 3 6 -45 -18 -36 -20 31 -22 -44 15 21 -49 40 -55 -9 32 10 53 -9 9 4 -54 -9 -22 -47 -60 -55 -36 45 57 0 17 38 5 -53 40 4 56 9 18 -12 18 -42 20 26 29 28 16 52 5 -50 -33 -55 25 21 -2 20 37 -38 -48 24 -37 51 -56 -7",
  "gain 168/1 11 6 -3 -1 3 -1 -1 -3 1 -5 0 -5 1 4 5 4 -5 2 4 3 0 6 -4 1 4 1 2 -4 -5 5 1 4 4 5 -3 2 1 3 -4 -4 5 2 -2 -3 5 -5 1 -5 -5 5 5 -4 -4 -2 -4 -3 3 -5 -1 4 -2 2 -3 -5 0 -3 5 -4 -1 5 3 2 2 5 -1 -5 -5 -5 -5 -5 5 5 6 4 -4 1 -1 -1 4 -3 2 4 -5 0 0 4 2 2 5 -3 -3 6 -4 0 5 -3 5 1 2 1 2 -1 4 0 -1 -1 -5 4 5 4 2 4 -5 -3 4 -1 4 3 -2 1 1 5 1 4 -2 2 -1 5 -5 0 -1 -1 1 -3 4 -5 -1 -3 4 -3 -1 3 5",
  "gain 89/3 2 4 10 2 42 -12 -35 40 36 32 59 -31 -21 17 0",
  "gain 51/1 22 1 -140 200 369 0 6 -6 70 153 -311 149 -37 390 -336 -162 7 193 133 -135 134 -72 88 118 203 1 -207 -183 -204 0 1 317 -104 -29 4 177 -33 12 398 129 -248 -148 -355 105 -17 -292 -20 5 74 -317 -241 -77 211 -369 -47 -113 131 221 -379 -304 -366 -191 179 3 200 180 -182 -133 397 -114 36 -301 57 6 207 223 -266 -140 -362 -54 -195 -215 -13 -315 -372 -348 -365 170 -22 322 69 98 6 -335 212 255 6 -278 323 -308 -137 -74 178 -162 256 -309 285 118 2 -213 59 6 -237 -21 -160 338 -173 -224 -361 -138 -40 -340 166 -372 -352 -136 125 326 357 262 6 95 -343 -297 -252 -75 373 -395 -197 293 366 -95 203 205 51 376 268 -293 82 2 -20 -137 -1 -273 -17 92 3 -228 51 -156 -254 293 -388 79 334 -201 6 -364 -240 -175 -321 233 -18 367 -257 396 57 -301 -6 -378 243 -324 63 -53 -70 6 -161 88 -282 243 -26 -254 -61 -174 353 -342 -216 330 62 166 -252 49 -248 -128 3 21 -148 -241 -374 -123 184 -97 -58 -229 2 102 -289 -75 67 94 -284 1 125 -342 246 6 284 -184 173 88 -107 -278 -137 372 -194 -27 42 -133 -156 -157 -301 -1 -104 25 1 -342 343 -100",
  "gain 164/1 14 6 3 0 3 -3 2 -5 3 -1 -3 0 1 -5 1 -2 -1 4 -3 -3 6 -3 3 -2 -3 -2 4 -4 -4 4 2 -1 -3 -2 -3 4 5 5 -2 4 -1 -2 -5 -4 3 1 -5 3 0 0 -1 5 6 2 -4 -5 1 2 -3 5 -1 -2 -3 4 0 -5 -3 0 4 4 -5 2 3 2 3 -4 -4 0 5 -2 0 1 4 -5 -1 -4 2 2 3 -5 3 3 -3 -5 1 -4 -2 4 1 -3 -4 -1 2 3 -5 -5 -4 -2 -1 0 6 4 5 4 2 3 -2 2 -4 0 -4 -3 -5 -1 -4 2 2 4 3 6 -1 -4 -4 -4 1 -3 3 4 -2 -2 -3 5 4 2 1 -3 -5 5 3 1 4 4 3 -5 1 -5 0 0 3 -2 0 1 4 0 1 3 -5 0",
  "gain 38/3 11 1 32 279 247 0 2 -289 143 -209 -330 -68 43 1 116 285 -379 1 -258 30 6 6 64 248 -353 -359 -365 256 235 -128 294 238 -121 243 155 -364 236 -298 -144 -276 4 -387 44 -158 -360 -106 -285 -88 -45 263 -230 -277 -339 4 126 -126 -314 77 204 146 -249 50 -274 123 -266 -100 3 191 -105 -120 -151 353 -311 358 159 -106 6 65 224 311 183 -174 265 -5 -194 161 327 -25 71 161 -90 227 89 80 -83 0",
  "gain 86/1 6 4 3 1 4 1 -5 0 -3 -2 0 3 0 2 2 -1 -2 -1 -5 -5 -3 4 -4 4 0 2 5 -5 3 1 2 0 -4 3 1 5 -3 1 2 5 0 -3 5 -2 4 4 -1 3 -4 2 -1 5 5 -3 1 -4 -5 1",
  "gain 150/1 15 3 185 -247 27 -114 236 221 -287 -12 63 5 68 -106 340 -39 -101 -39 0 138 168 209 -7 263 -71 -394 363 6 111 -11 54 -93 -212 149 -89 -252 46 189 -14 195 -163 -310 -62 -69 222 -152 2 -191 36 -390 -374 -352 -138 4 109 -93 149 392 -81 151 234 47 129 129 344 301 3 -2 75 -34 -359 208 292 -41 63 -390 5 -331 137 -166 -299 19 -17 112 10 264 174 187 -243 -208 31 98 3 50 385 239 201 -49 308 142 364 -306 1 -29 -75 -25 0 6 -82 124 -221 -287 271 -99 306 -49 121 30 246 -240 136 -104 123 -188 117 -208 3 -214 -339 245 178 217 -291 -39 183 246 5 340 -357 308 21 -390 -398 -86 327 307 166 -396 -89 7 -300 200 0 5 -370 -199 -221 109 387 166 180 -128 262 144 126 -253 188 -197 20",
  "gain 32/1 5 4 377 121 -291 -371 -298 -323 -226 135 102 78 227 40 6 -337 265 -388 300 389 192 -70 -253 332 -157 -38 -118 -227 -367 -127 243 -299 196 0 2 -204 60 238 -6 -380 -345 1 5 196 382",
  "gain 113/1 19 1 -2 -2 -5 1 4 -3 0 0 6 2 -1 1 4 -1 2 -4 -2 5 1 5 4 -2 1 -1 1 2 -5 6 -2 -4 -3 -3 0 1 -3 -5 -1 1 3 0 -4 0 3 1 0 1 5 -4 -4 1 0 3 -2 1 -2 2 -1 0 -2 1 -5 -1 5 -5 0 -3 -2 -3 -4 -2 -1 3 -3 3 2 2 -2 -3 2 0 -2 1 1 5 4 1 -1 2 3 1 -2 2 5 1 -1 4 2 4 0 3 -2 1 4 3 -2 -3 -4 5 3 -4 4 -1 1 -5 5 4 -3 -1 -5 1 -4 -3 -2 2 -2 5 -4 -4 3 0 6 3 -1 -2 -4 -1 -4 -2 -1 -3 1 -1 0 1 2 5 5 -3 -1 1 -5 0 5 6 5 0 1 -5 5 2 -2 1 0 5 -4 -3 -1 -4 -1 4 -2 5 0 3 -5 4 -3 1 -2 -1 -3 1 -5",
  "gain 80/3 20 1 178 -167 183 3 333 133 -140 45 286 300 189 -43 -400 0 6 382 395 271 -107 -357 199 221 312 -352 -150 297 -287 -362 -74 -185 395 -47 367 0 3 311 361 3 365 230 -174 -113 139 -308 2 34 53 -52 308 115 356 5 243 240 63 120 -345 292 315 -190 38 289 124 396 -270 101 380 1 -356 319 172 2 -222 159 -233 399 252 -159 4 -134 -145 -340 -228 -34 -45 21 -306 -194 251 -82 -260 1 302 323 98 5 94 -157 322 -153 -394 127 308 55 -264 256 -41 314 -94 -264 324 1 201 176 -154 2 244 -280 161 34 378 -227 5 282 -242 213 72 384 15 -189 -283 306 -104 -388 -31 98 -189 -356 0 2 -89 -199 -287 318 -84 58 0 1 -68 55 79",
  "gain 93/2 5 4 -327 -354 -389 79 368 97 -315 365 334 -61 356 177 2 -289 260 100 44 100 -206 6 156 -71 -392 -33 -307 259 -108 242 228 348 268 316 -143 268 -149 -320 -259 365 0 0",
  "gain 19/1 11 1 21 7 48 5 -39 -47 40 32 46 -21 35 18 -19 -12 -37 22 45 -15 -20 1 -13 -43 10 2 47 46 -28 -30 -53 -55 0 4 42 20 57 44 30 -9 55 -54 60 -33 3 -6 3 33 -40 -22 17 14 20 -50 -42 28 1 -40 -43 -4 5 -9 -49 -55 48 -4 1 -36 -33 32 -13 -60 -56 47 18 49 6 40 5 -6 -42 -24 -51 24 -53 5 30 -7 53 -17 -52 -4 -59 25 45 1 55 32 -39",
  "gain 76/1 14 6 12 26 -16 12 -35 0 -50 9 -19 6 -2 -6 8 56 20 50 -41 -9 4 19 -50 43 43 -53 32 26 -18 17 24 -22 12 4 -7 -13 1 24 22 -43 -22 50 -17 7 53 21 0 6 -36 -32 26 34 -3 28 -50 -42 24 14 -13 11 14 60 -7 -14 7 -30 4 -4 -10 -27 -46 -31 -37 53 -35 10 35 -46 -32 6 47 -28 23 -48 -36 7 25 -28 30 2 -31 10 -2 -32 9 13 29 -46 5 5 56 15 12 -50 48 -8 26 -51 42 -4 -43 50 4 10 4 31 47 36 -46 20 32 5 -47 -2 46 27 -10 4 -39 -36 12 0 39 -49 -43 -13 39 19 -53 -9 1 -54 -13 -55 0 5 16 -33 -2 -22 -45 30 -43 -6 56 53 -49 19 51 -35 12 0",
  "gain 91/1 11 5 -51 381 353 296 -389 -139 -275 -155 -19 125 354 137 -35 339 100 0 6 218 -39 -298 -36 162 -65 217 -285 -366 291 -152 -140 -38 -203 310 57 -379 195 3 -284 -379 99 -287 -325 -136 -211 -247 167 2 303 285 -11 -253 202 -144 4 306 379 -125 54 -386 -375 -50 -246 98 113 95 -368 6 -364 -324 -214 235 260 295 214 1 87 -238 309 59 2 -166 225 129 -323 -31 2 140 -179 -82 -266 203 239 0 1 -227 -31 344 3 -61 190 79 -3 -38 -79 -394 -57 193",
  "gain 86/1 0",
  "gain 118/3 1 5 -3 5 -3 -1 1 -1 -4 3 -1 0 4 4 3 4 -3",
  "gain 3/1 24 0 6 -196 392 36 248 185 249 -299 -29 -112 -157 -256 297 -327 -89 381 -51 357 -29 4 250 -149 -42 163 332 15 -58 -339 321 -55 287 -70 6 93 115 -24 -151 -160 -43 -246 -262 -190 -393 287 64 14 56 5 182 390 -91 1 200 -333 -253 2 337 -85 -142 344 185 164 5 -52 -325 -206 197 -319 198 -217 -89 194 -39 79 -35 393 306 38 5 -331 96 -74 -221 -118 -137 159 -377 376 -232 241 -126 -158 321 -380 1 -352 9 58 1 217 -111 113 5 -299 -199 -153 351 -342 -268 215 -351 -319 -325 189 -51 336 -261 -395 1 -123 149 257 0 5 -70 -372 -183 -71 -66 367 -373 264 97 15 224 295 -55 -222 -342 6 24 -354 -311 241 227 -58 394 106 212 9 -137 74 -387 -374 -76 177 269 -80 0 3 228 327 341 -63 -240 -305 -381 -241 -185 1 142 385 -308 2 -30 33 -48 151 296 202 6 168 -243 273 216 188 -62 -165 358 233 -136 328 89 381 -368 394 262 -84 267 6 162 323 64 172 -116 -30 135 142 -120 -265 -142 -391 171 87 -298 271 392 -29 1 243 -167 10 6 -308 -372 239 -263 -275 -339 156 113 -191 168 396 -214 -135 220 -26 355 -248 -219 6 355 397 -235 141 -371 -41 396 326 -152 52 110 -182 251 -48 -2 71 -183 -69",
  "gain 28/3 23 0 0 6 5 1 5 0 -5 -2 4 1 1 1 5 5 -2 -5 -1 -5 -1 1 1 -2 0 -2 2 1 5 -1 -1 2 -2 4 -3 2 -1 -3 -1 -1 -4 0 -5 2 -2 -3 2 5 4 4 2 -2 4 0 6 -2 0 -5 2 -3 1 -3 -1 5 -5 -4 -3 -5 -3 -1 -3 3 0 0 6 -3 2 5 1 -4 1 0 5 5 1 0 -5 4 -2 -2 5 -5 -5 1 3 4 -2 4 1 -4 -5 -5 0 -4 -4 -4 2 -3 3 1 0 1 -2 5 3 1 5 3 3 0 4 0 2 -4 0 -2 -2 -4 -1 -3 -5 -1 -1 0 0 1 3 -5 1 6 3 0 -1 -5 0 -5 5 2 3 -1 3 0 1 -1 1 1 0 3 3 1 -3 1 1 1 -3 5 -5 -2",
  "gain 129/2 22 4 347 -14 -154 -197 279 -282 -312 235 -366 333 -350 15 5 171 -68 301 261 53 162 284 -77 66 191 -400 84 364 262 81 4 -50 206 159 -11 -160 244 361 -13 -37 329 -335 2 4 -128 227 275 293 -71 -327 243 156 280 -172 227 383 2 -132 84 338 -44 134 203 3 184 -174 -255 -333 375 141 -28 136 -191 4 -227 -26 -156 289 -224 -244 277 71 -219 255 267 -356 2 -10 -30 38 -275 19 -243 5 -143 -16 -295 -27 -35 278 135 133 -91 63 278 -310 -119 5 -103 3 311 -286 60 249 89 348 -222 377 129 1 -394 296 -267 2 100 133 276 -157 237 -21 4 -52 -10 -142 -382 169 -195 -400 184 -135 -341 204 -218 2 335 157 -119 -69 -139 -153 2 48 -307 137 251 105 -310 1 -269 33 -103 4 399 -20 -356 334 53 -16 -25 -358 329 371 -98 17 3 263 222 -138 -40 -156 -6 192 -268 233 1 328 194 -19 0 5 -192 -63 -328 -319 374 56 -12 2 138 24 108 258 375 -374 -290 4 177 73 73 317 46 24 84 -220 -334 50 7 103"]
#eval show IO Unit from do
  let text := "\n".intercalate questions
  match answers.run (text.split Char.isWhitespace |>.toList.map (·.toString) |>.filter (· ≠ "")) with
  | .ok (lines, rest) => for (k, l) in (List.range lines.length).zip lines do IO.println s!"answer {k} {l}"
                         IO.println s!"unread tokens: {rest.length}"
  | .error e => IO.println s!"ERROR {e}"
end Reader
