import Formal.Apprentice
import Draft.Evidence
set_option autoImplicit false

/-!
# Programs that run, with exact arithmetic

The other files speak about real numbers. These definitions are programs over rational numbers: no rounding anywhere.
They are used in two ways. `solve` is the reference against which the Rust code is tested with random histories; the
Rust code itself is not proved. `certifiedGain` and `certifiedGainIssued` read forecasts and observations in hundredths
of a degree and return a lower bound for the total true advantage of the new model. `Evidence.lean` says what that means
and what must be fixed in advance. The theorems say that the programs compute what the mathematics means.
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

/-- **What the program returns is exactly the correction of the theory.** That it never returns `none` for such a
history is tested, not proved. -/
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

/-- Lower bound for the total true advantage, at the 5 % level with bets of size 1/2. One unit is `c`, except on a day
when the mean disagreement is more than `c`: then it is the disagreement, and a loss of any size costs at most one unit.
A result below 0 does not say that the new model is not better: even one that wins everything needs 10 days to get
above 0. The two constants are rational upper bounds of `log 20` and of `price (1/2) = log 2 - 1/2`. -/
def certifiedGain (c : ℚ) (days : List (List CaseZ)) : ℚ :=
  (days.map (gainQ c)).sum - 2 * (3 + 1931471808 / 10000000000 * (days.map fun d => gainQ c d ^ 2).sum)

/-- Number of days when the mean disagreement is more than `c`, so that the unit is not `c`. It should be printed next
to the lower bound. -/
def daysAbove (c : ℚ) (days : List (List CaseZ)) : ℕ :=
  days.countP fun day => c < ((day.map fun k => |k.old - k.new|).sum : ℤ) / day.length

/-- Price of the 5 % level when forecasts are issued up to `d` = 0, 1, 2 or 3 days before the day they are judged on:
rational upper bounds of `(d + 1) * log ((d + 1) / 0.05)`. -/
def levelPrice : Fin 4 → ℚ
  | 0 => 3
  | 1 => 738 / 100
  | 2 => 1229 / 100
  | 3 => 1753 / 100

/-- The lower bound for forecasts issued up to `d` days before the day they are judged on: `d` is 3 when forecasts for
one, two and three days ahead are judged together. A new model that wins everything then needs 58 days to get above
0. -/
def certifiedGainIssued (d : Fin 4) (c : ℚ) (days : List (List CaseZ)) : ℚ :=
  (days.map (gainQ c)).sum -
    2 * (levelPrice d + 1931471808 / 10000000000 * (days.map fun day => gainQ c day ^ 2).sum)

/-- With `d = 0` it is the same program. -/
lemma certifiedGainIssued_zero : certifiedGainIssued 0 = certifiedGain := rfl

/-- Auxiliary: the first constant of `certifiedGain` is an upper bound of `log 20`. -/
lemma log_twenty_le : Real.log 20 ≤ 3 := by
  rw [Real.log_le_iff_le_exp (by norm_num)]
  calc (20 : ℝ) ≤ 2.7182818283 ^ 3 := by norm_num
    _ ≤ Real.exp 1 ^ 3 := by gcongr; exact Real.exp_one_gt_d9.le
    _ = Real.exp 3 := by rw [← Real.exp_natCast_mul]; norm_num

/-- Auxiliary: the constants of `levelPrice` are upper bounds of the logarithms they replace. -/
lemma le_levelPrice (d : Fin 4) : (d + 1) * Real.log ((d + 1) / (1 / 20)) ≤ levelPrice d := by
  have h40 : Real.log 40 = 3 * Real.log 2 + Real.log 5 := by norm_num [← Real.log_rpow, ← Real.log_mul]
  have h60 : Real.log 60 = 2 * Real.log 2 + Real.log 3 + Real.log 5 := by
    norm_num [← Real.log_rpow, ← Real.log_mul]
  have h80 : Real.log 80 = 4 * Real.log 2 + Real.log 5 := by norm_num [← Real.log_rpow, ← Real.log_mul]
  fin_cases d <;> norm_num [levelPrice] <;>
    linarith [log_twenty_le, Real.log_two_lt_d9, Real.log_three_lt_d9, Real.log_five_lt_d9]

/-- Auxiliary: the second constant of both programs is an upper bound of `price (1/2)`. -/
lemma price_half_le : Evidence.price (1 / 2) ≤ 1931471808 / 10000000000 := by
  have h : Evidence.price (1 / 2) = Real.log 2 - 1 / 2 := by
    rw [Evidence.price, show (1 : ℝ) - 1 / 2 = 2⁻¹ by norm_num, Real.log_inv, neg_neg]
  linarith [Real.log_two_lt_d9]

/-- The rational program never promises more than the theorem allows. -/
theorem certifiedGainIssued_le (d : Fin 4) (c : ℚ) (day : ℕ → List CaseZ) (t : ℕ) :
    (certifiedGainIssued d c ((List.range t).map day) : ℝ) ≤
      Evidence.lowerBoundIssued d (1 / 2) (1 / 20) (fun i => (gainQ c (day i) : ℝ)) t := by
  have hsq : 0 ≤ ∑ i ∈ range t, (gainQ c (day i) : ℝ) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have hprice := mul_le_mul_of_nonneg_right price_half_le hsq
  have hsum (f : ℕ → ℝ) : ((List.range t).map f).sum = ∑ i ∈ range t, f i := rfl
  have hlevel := le_levelPrice d
  simp only [certifiedGainIssued, Evidence.lowerBoundIssued]
  push_cast
  simp only [List.map_map, Function.comp_def, Rat.cast_pow, hsum]
  linarith

/-- The same for `certifiedGain`, which is the case `d = 0`. -/
theorem certifiedGain_le (c : ℚ) (day : ℕ → List CaseZ) (t : ℕ) :
    (certifiedGain c ((List.range t).map day) : ℝ) ≤
      Evidence.lowerBound (1 / 2) (1 / 20) (fun i => (gainQ c (day i) : ℝ)) t := by
  rw [← Evidence.lowerBoundIssued_zero]
  exact certifiedGainIssued_le 0 c day t

variable {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- **What the printed number guarantees.** With probability at least 95 %, at every time at once, the total true
advantage of the new model (the sum of the gains expected on the eve of each day) is larger than the printed number. The
first day, `c` and the two systems are fixed in advance, and the score of a day is final before the next one. -/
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

/-- **The guarantee at the time of issue.** The same for forecasts issued up to `d` days before (at most three), about
the sum of the gains expected when the oldest forecasts of each day were issued. Days are counted from the first
issue. -/
theorem certifiedGainIssued_valid [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) (d : Fin 4) {c : ℚ} (hc : 0 < c)
    (day : ℕ → Ω → List CaseZ) (hm : ∀ i, StronglyMeasurable[ℱ (i + 1)] fun ω => (gainQ c (day i ω) : ℝ)) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[fun ω => (gainQ c (day i ω) : ℝ) | ℱ (i - d)]) ω ≤
      (certifiedGainIssued d c ((List.range t).map fun i => day i ω) : ℝ)} ≤ ENNReal.ofReal (1 / 20) := by
  refine (measure_mono ?_).trans
    (Evidence.lowerBound_valid_issued ℱ d hm (fun i ω => ?_) one_half_pos one_half_lt_one (by norm_num))
  · rintro ω ⟨t, ht⟩
    exact ⟨t, ht.trans (certifiedGainIssued_le d c (fun i => day i ω) t)⟩
  · rw [gainQ_correct]
    exact Evidence.gain_bounded (by exact_mod_cast hc) _

end Exact

run_cmd do
  let env ← Lean.getEnv
  if (← Lean.MonadLog.hasErrors) then throwError "not saved"
  Lean.writeModule (env.setMainModule `Draft.Exact) "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work/lib/Draft/Exact.olean"
