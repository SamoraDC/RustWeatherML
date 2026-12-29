import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.BorelCantelli
import Mathlib.Probability.UniformOn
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

/-! # Auditor: what the statements of Evidence.lean and Exact.lean do and do not say. Nothing here belongs to the project. -/
namespace Audit
open MeasureTheory Finset Evidence
open scoped ENNReal

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- The "true advantage" is a genuine conditional expectation, never the value 0 that Lean gives when the expectation does not exist:
it has the same average as the score over every event known before the observations. -/
theorem advantage_is_genuine [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1) (i : ℕ) :
    Integrable (X i) μ ∧ ∀ s, MeasurableSet[ℱ i] s → ∫ ω in s, (μ[X i | ℱ i]) ω ∂μ = ∫ ω in s, X i ω ∂μ := by
  have hi : Integrable (X i) μ := .of_bound ((hX i).mono (ℱ.le _)).aestronglyMeasurable 1 (ae_of_all _ (hb i))
  exact ⟨hi, fun s hs => setIntegral_condExp (ℱ.le i) hi hs⟩

/-- The meaning rests on the chosen information. If the information is taken too large (everything is "known"), the true advantage is the
observed score, no luck is removed, and the guarantee holds without saying anything. -/
theorem empty_if_everything_is_known [IsProbabilityMeasure μ] {X : ℕ → Ω → ℝ} (hX : ∀ i, StronglyMeasurable (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) (hα1 : α < 1) :
    (∀ i, μ[X i | (Filtration.const ℕ m0 le_rfl : Filtration ℕ m0) i] = X i) ∧
      {ω | ∃ t, ∑ i ∈ range t, (μ[X i | (Filtration.const ℕ m0 le_rfl : Filtration ℕ m0) i]) ω ≤ lowerBound l α (fun i => X i ω) t} = ∅ := by
  have h : ∀ i, μ[X i | (Filtration.const ℕ m0 le_rfl : Filtration ℕ m0) i] = X i := fun i =>
    condExp_of_stronglyMeasurable (μ := μ) le_rfl (hX i) (.of_bound (hX i).aestronglyMeasurable 1 (ae_of_all _ (hb i)))
  refine ⟨h, Set.eq_empty_iff_forall_notMem.2 fun ω ⟨t, ht⟩ => ?_⟩
  simp only [h, lowerBound] at ht
  have h1 : 0 < Real.log (1 / α) := Real.log_pos (by rw [lt_div_iff₀ hα]; linarith)
  have h2 : 0 ≤ price l * ∑ i ∈ range t, X i ω ^ 2 := mul_nonneg (price_nonneg hl1) (sum_nonneg fun i _ => sq_nonneg _)
  have h3 : 0 < (Real.log (1 / α) + price l * ∑ i ∈ range t, X i ω ^ 2) / l := by positivity
  linarith

/-- What a promotion rule needs, without any hypothesis about the model: the chance of ever showing a bound `≥ 0` at a moment when the total
true advantage so far is `≤ 0` is at most `α`. It covers a model that is better at first and worse later. -/
theorem promotion_rarely_wrong [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1) {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0 ∧ 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  refine (measure_mono ?_).trans (lowerBound_valid ℱ hX hb hl0 hl1 hα)
  rintro ω ⟨t, h, h'⟩
  exact ⟨t, h.trans h'⟩

/-- `false_promotion` is the special case in which the total true advantage is never positive. -/
theorem false_promotion_of [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1) {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α)
    (hnull : ∀ t, ∀ᵐ ω ∂μ, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0) : μ {ω | ∃ t, 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  refine (measure_mono_ae ?_).trans (promotion_rarely_wrong ℱ hX hb hl0 hl1 hα)
  filter_upwards [ae_all_iff.2 hnull] with ω hω ⟨t, ht⟩
  exact ⟨t, hω t, ht⟩

/-- Starting, pausing or stopping is allowed when it is decided BEFORE the observations of each day (`A i` = "day `i` counts", known in advance):
the guarantee then speaks about the days that count. -/
theorem days_chosen_in_advance [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1) {A : ℕ → Set Ω} (hA : ∀ i, MeasurableSet[ℱ i] (A i))
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (A i).indicator (μ[X i | ℱ i]) ω ≤ lowerBound l α (fun i => (A i).indicator (X i) ω) t} ≤ ENNReal.ofReal α := by
  have hi : ∀ i, Integrable (X i) μ := fun i => (advantage_is_genuine ℱ hX hb i).1
  refine (measure_mono_ae ?_).trans (lowerBound_valid ℱ (X := fun i => (A i).indicator (X i))
    (fun i => (hX i).indicator (ℱ.mono i.le_succ _ (hA i))) (fun i ω => ?_) hl0 hl1 hα)
  · filter_upwards [ae_all_iff.2 fun i => condExp_indicator (hi i) (hA i)] with ω hω ⟨t, ht⟩
    exact ⟨t, by simpa only [hω] using ht⟩
  · by_cases h : ω ∈ A i <;> simp [h, hb i ω]

/-- While the two models never disagree by more than `c` on average, `c * gain` is the mean reduction of the error in degrees ... -/
theorem gain_in_degrees {c : ℝ} (hc : 0 < c) {day : List Case} (h : disagreement day ≤ c) :
    c * gain c day = (day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum / day.length := by
  rw [gain, max_eq_left h]
  field_simp

/-- ... and beyond `c` a loss is cut to one unit, however large it is in degrees: 27 days won by 1 degree and 3 days lost by 100 degrees
(`c` = 1 degree) give a positive "guarantee", while the new model is 273 degrees worse in total. -/
theorem large_losses_are_hidden : ∃ days : List (List Exact.CaseZ), 6 < Exact.certifiedGain 100 days ∧
    (days.map fun d => ((d.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum : ℤ)).sum = -27300 := by
  refine ⟨List.replicate 27 [⟨0, 100, 100⟩] ++ List.replicate 3 [⟨0, 10000, 0⟩], ?_, ?_⟩
  · norm_num [Exact.certifiedGain, Exact.gainQ, List.replicate]
  · simp [List.replicate]

/-- The unit may change sign when the disagreement of the day is NOT known before the observations (here: which of two stations reports).
Both cases equally likely, `c` = 1 degree: the expected gain is positive and the expected change of the error is a loss of 4 degrees. -/
theorem sign_can_flip : ∃ a b : List Exact.CaseZ, 0 < (Exact.gainQ 100 a + Exact.gainQ 100 b) / 2 ∧
    ((a.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum + (b.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum : ℤ) / 2 = -400 := by
  refine ⟨[⟨0, 100, 100⟩], [⟨0, 1000, 50⟩], ?_, ?_⟩ <;> norm_num [Exact.gainQ]

/-- When the divisor of the day IS known before the observations, the true advantage times the divisor is the expected reduction in degrees. -/
theorem advantage_in_degrees [IsProbabilityMeasure μ] {m : MeasurableSpace Ω} (hm : m ≤ m0) {D N : Ω → ℝ} (hN : StronglyMeasurable[m] N)
    (hpos : ∀ ω, 0 < N ω) (hD : Integrable D μ) (hb : ∀ ω, |D ω / N ω| ≤ 1) :
    ∀ᵐ ω ∂μ, (μ[fun ω => D ω / N ω | m]) ω * N ω = (μ[D | m]) ω := by
  have hdiv : Integrable (fun ω => D ω / N ω) μ := by
    refine .of_bound ?_ 1 (ae_of_all _ hb)
    exact (hD.1.mul (hN.mono hm).aestronglyMeasurable.inv₀).congr (ae_of_all _ fun ω => (div_eq_mul_inv _ _).symm)
  have he : (fun ω => D ω / N ω) * N = D := funext fun ω => div_mul_cancel₀ _ (hpos ω).ne'
  have h := condExp_mul_of_stronglyMeasurable_right (μ := μ) hN (by rwa [he]) hdiv
  rw [he] at h
  filter_upwards [h] with ω hω using hω.symm

end Audit

namespace Audit
open MeasureTheory Finset Evidence
open scoped ENNReal

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-! Forecasts up to three days ahead: the forecast for day `i` was issued with the information `ℱ (i - 2)` (before the observations of day `i - 2`). -/

open ProbabilityTheory in
/-- **Counterexample.** Every forecast has expected advantage 0 at the moment it is issued, and still the 5 % bound of the project (same constants)
is above the total of those advantages with probability more than 5 %. So the guarantee is false when "true advantage" is read as
"advantage expected when the forecasts were issued" and forecasts are made up to three days ahead. -/
theorem at_issue_reading_is_false : ∃ (Ω : Type) (m0 : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ) (ℱ : Filtration ℕ m0)
    (X : ℕ → Ω → ℝ), (∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) ∧ (∀ i ω, |X i ω| ≤ 1) ∧ (∀ i, μ[X i | ℱ (i - 2)] =ᵐ[μ] 0) ∧
    ENNReal.ofReal (1 / 20) < μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ (i - 2)]) ω ≤ lowerBound (1 / 2) (1 / 20) (fun i => X i ω) t} := by
  -- one fair coin decides who wins on three consecutive days; it is tossed on the first of them
  let P : Measure (ℕ → Bool) := Measure.infinitePi fun _ => uniformOn Set.univ
  let f : ℕ → (ℕ → Bool) → ℝ := fun k ω => if ω k then 1 else -1
  have hfm : ∀ k, Measurable (f k) := fun k => (measurable_of_finite fun b : Bool => if b then (1 : ℝ) else -1).comp (measurable_pi_apply k)
  have hf : ∀ k, StronglyMeasurable (f k) := fun k => (hfm k).stronglyMeasurable
  have hind : iIndepFun f P := iIndepFun_infinitePi (X := fun _ (b : Bool) => if b then (1 : ℝ) else -1) fun _ => measurable_of_finite _
  have hmean : ∀ k, ∫ ω, f k ω ∂P = 0 := fun k => by
    have h := measurePreserving_eval_infinitePi (fun _ : ℕ => uniformOn (Set.univ : Set Bool)) k
    have h1 : ∫ ω, f k ω ∂P = ∫ b : Bool, (if b then (1 : ℝ) else -1) ∂(uniformOn Set.univ) := by
      rw [← h.map_eq, integral_map h.measurable.aemeasurable (measurable_of_finite _).aestronglyMeasurable]
    rw [h1, integral_fintype .of_finite, Fintype.sum_bool]
    simp only [measureReal_def, uniformOn_univ, Measure.count_singleton]
    simp
  let N := Filtration.natural f hf
  let ℱ : Filtration ℕ inferInstance := ⟨fun n => N ((n - 1) / 3), fun a b h => N.mono (by omega), fun n => N.le _⟩
  let X : ℕ → (ℕ → Bool) → ℝ := fun i ω => if i < 3 then 0 else f (i / 3) ω
  have hzero : ∀ i, P[X i | ℱ (i - 2)] =ᵐ[P] 0 := fun i => by
    by_cases hi : i < 3
    · have : X i = 0 := funext fun ω => ite_eq_left hi
      rw [this, condExp_zero]
    · have h1 : X i = f (i / 3) := funext fun ω => ite_eq_right hi
      have h2 : ℱ (i - 2) = N (i / 3 - 1) := by
        change N ((i - 2 - 1) / 3) = _
        congr 1; omega
      rw [h1, h2]
      filter_upwards [hind.condExp_natural_ae_eq_of_lt hf (show i / 3 - 1 < i / 3 by omega)] with ω hω
      rw [hω, hmean]; rfl
  refine ⟨ℕ → Bool, inferInstance, P, inferInstance, ℱ, X, fun i => ?_, fun i ω => ?_, hzero, ?_⟩
  · by_cases hi : i < 3
    · have : X i = 0 := funext fun ω => ite_eq_left hi
      rw [this]; exact stronglyMeasurable_zero
    · have h1 : X i = f (i / 3) := funext fun ω => ite_eq_right hi
      have h2 : ℱ (i + 1) = N (i / 3) := by
        change N ((i + 1 - 1) / 3) = _
        congr 1
      rw [h1, h2]
      exact Filtration.stronglyAdapted_natural hf _
  · by_cases hi : i < 3
    · simp [X, hi]
    · by_cases h : ω (i / 3) <;> simp [X, f, hi, h]
  · -- four wins of the same model in a row have probability 1/16
    have hq : uniformOn (Set.univ : Set Bool) {true} = ENNReal.ofReal (1 / 2) := by
      rw [uniformOn_univ, ENNReal.ofReal_div_of_pos two_pos]
      simp
    have hA : P (Set.pi (({1, 2, 3, 4} : Finset ℕ) : Set ℕ) fun _ => {true}) = ENNReal.ofReal (1 / 16) := by
      rw [Measure.infinitePi_pi _ fun _ _ => measurableSet_singleton _]
      simp only [hq, prod_const]
      rw [← ENNReal.ofReal_pow (by norm_num)]
      norm_num
    refine lt_of_lt_of_le (b := P (Set.pi (({1, 2, 3, 4} : Finset ℕ) : Set ℕ) fun _ => {true})) ?_ (measure_mono_ae ?_)
    · rw [hA, ENNReal.ofReal_lt_ofReal_iff (by norm_num)]
      norm_num
    · filter_upwards [ae_all_iff.2 hzero] with ω h0 hω
      refine ⟨15, ?_⟩
      have h1 : ω 1 = true := hω 1 (by simp)
      have h2 : ω 2 = true := hω 2 (by simp)
      have h3 : ω 3 = true := hω 3 (by simp)
      have h4 : ω 4 = true := hω 4 (by simp)
      have hS : ∑ i ∈ range 15, X i ω = 12 := by norm_num [sum_range_succ, X, f, h1, h2, h3, h4]
      have hV : ∑ i ∈ range 15, X i ω ^ 2 = 12 := by norm_num [sum_range_succ, X, f, h1, h2, h3, h4]
      have hlog : Real.log (1 / (1 / 20)) ≤ 3 := by simpa using Exact.log_twenty_le
      have hp := Exact.price_half_le
      simp only [h0, lowerBound, hS, hV]
      norm_num at hlog hp ⊢
      linarith

/-- Splitting the days into three staggered groups. -/
lemma sum_groups (f : ℕ → ℝ) (t : ℕ) : ∑ j : Fin 3, ∑ i ∈ range t, (if i % 3 = (j : ℕ) then f i else 0) = ∑ i ∈ range t, f i := by
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  have h : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  rcases h with h | h | h <;> simp [Fin.sum_univ_three, h]

/-- **The smallest correct version for forecasts up to three days ahead**, with the advantage expected when the forecasts were issued: the same bound
with `log (1 / α)` replaced by `3 * log (3 / α)`. For `α = 1/20` the constant 3 of the program becomes 12.3. -/
theorem lowerBound_valid_at_issue [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1) {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω : Ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ (i - 2)]) ω ≤
      ∑ i ∈ range t, X i ω - (3 * Real.log (3 / α) + price l * ∑ i ∈ range t, X i ω ^ 2) / l} ≤ ENNReal.ofReal α := by
  -- group `j` looks only at the days `i % 3 = j`; between two of them the forecasts of the next one were already issued
  let 𝒢 : Fin 3 → Filtration ℕ m0 := fun j =>
    ⟨fun i => ℱ (i - (i + 2 - j) % 3), fun a b h => ℱ.mono (by have := j.2; omega), fun i => ℱ.le _⟩
  let Y : Fin 3 → ℕ → Ω → ℝ := fun j i ω => if i % 3 = (j : ℕ) then X i ω else 0
  have hY : ∀ j i, StronglyMeasurable[𝒢 j (i + 1)] (Y j i) := fun j i => by
    by_cases h : i % 3 = (j : ℕ)
    · have h1 : Y j i = X i := funext fun ω => ite_eq_left h
      rw [h1]
      exact (hX i).mono (ℱ.mono (by have := j.2; omega))
    · have h1 : Y j i = 0 := funext fun ω => ite_eq_right h
      rw [h1]
      exact stronglyMeasurable_zero
  have hYb : ∀ j i ω, |Y j i ω| ≤ 1 := fun j i ω => by
    by_cases h : i % 3 = (j : ℕ) <;> simp [Y, h, hb i ω]
  have hc : ∀ j i ω, (μ[Y j i | 𝒢 j i]) ω = if i % 3 = (j : ℕ) then (μ[X i | ℱ (i - 2)]) ω else 0 := fun j i ω => by
    by_cases h : i % 3 = (j : ℕ)
    · have h1 : Y j i = X i := funext fun ω => ite_eq_left h
      have h2 : 𝒢 j i = ℱ (i - 2) := by
        change ℱ (i - (i + 2 - j) % 3) = _
        congr 1
        have := j.2
        omega
      rw [h1, h2, ite_eq_left h]
    · have h1 : Y j i = 0 := funext fun ω => ite_eq_right h
      rw [h1, condExp_zero, ite_eq_right h]
      rfl
  let B : Fin 3 → Set Ω := fun j => {ω | ∃ t, ∑ i ∈ range t, (μ[Y j i | 𝒢 j i]) ω ≤ lowerBound l (α / 3) (fun i => Y j i ω) t}
  have hB : ∀ j, μ (B j) ≤ ENNReal.ofReal (α / 3) := fun j => lowerBound_valid (𝒢 j) (hY j) (hYb j) hl0 hl1 (by positivity)
  calc μ _ ≤ μ (⋃ j, B j) := measure_mono ?_
    _ ≤ ∑ j, μ (B j) := measure_iUnion_fintype_le _ _
    _ ≤ ∑ _j : Fin 3, ENNReal.ofReal (α / 3) := sum_le_sum fun j _ => hB j
    _ = ENNReal.ofReal α := by
      rw [← ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity]
      congr 1
      simp
      ring
  rintro ω ⟨t, ht⟩
  by_contra hω
  simp only [B, Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hω
  have h : ∑ j : Fin 3, lowerBound l (α / 3) (fun i => Y j i ω) t < ∑ j : Fin 3, ∑ i ∈ range t, (μ[Y j i | 𝒢 j i]) ω :=
    sum_lt_sum_of_nonempty univ_nonempty fun j _ => hω j t
  simp only [hc, sum_groups] at h
  have h2 : ∑ j : Fin 3, ∑ i ∈ range t, Y j i ω = ∑ i ∈ range t, X i ω := sum_groups (fun i => X i ω) t
  have h3 : ∑ j : Fin 3, ∑ i ∈ range t, Y j i ω ^ 2 = ∑ i ∈ range t, X i ω ^ 2 := by
    rw [← sum_groups (fun i => X i ω ^ 2) t]
    refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
    by_cases hj : i % 3 = (j : ℕ) <;> simp [Y, hj]
  simp only [lowerBound, sum_sub_distrib, ← sum_div, sum_add_distrib, ← mul_sum, h2, h3] at h
  have h4 : (1 : ℝ) / (α / 3) = 3 / α := by field_simp
  simp only [h4, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  push_cast at h
  linarith

end Audit

#print axioms Audit.advantage_in_degrees
#print axioms Audit.at_issue_reading_is_false
#print axioms Audit.lowerBound_valid_at_issue
