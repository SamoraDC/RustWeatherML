import Formal.Apprentice
import Formal.Evidence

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

/-! Scratch only: axioms of every theorem and of every auxiliary lemma. -/

#print axioms Exact.runQ_correct
#print axioms Exact.solve_correct
#print axioms Exact.gainQ_correct
#print axioms Exact.certifiedGain_le
#print axioms Exact.certifiedGain_valid
#print axioms Exact.toReal_empty
#print axioms Exact.toReal_fade
#print axioms Exact.toReal_learn
#print axioms Exact.mulVec_of_solves
#print axioms Exact.log_twenty_le
#print axioms Exact.price_half_le

/-! Where `sorryAx` would come from. -/

#print axioms Evidence.gain_bounded
#print axioms Evidence.lowerBound_valid

/-- The same proof as `certifiedGain_valid`, with the two theorems of `Evidence` it uses as hypotheses. -/
theorem Exact.certifiedGain_valid_of_evidence {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}
    (gain_bounded : ∀ {c : ℝ} (_ : 0 < c) (day : List Evidence.Case), |Evidence.gain c day| ≤ 1)
    (lowerBound_valid : ∀ [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
      (_ : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (_ : ∀ i ω, |X i ω| ≤ 1)
      {l : ℝ} (_ : 0 < l) (_ : l < 1) {α : ℝ} (_ : 0 < α),
      μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ Evidence.lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α)
    [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {c : ℚ} (hc : 0 < c)
    (day : ℕ → Ω → List Exact.CaseZ)
    (hm : ∀ i, StronglyMeasurable[ℱ (i + 1)] fun ω => (Exact.gainQ c (day i ω) : ℝ)) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[fun ω => (Exact.gainQ c (day i ω) : ℝ) | ℱ i]) ω ≤
      (Exact.certifiedGain c ((List.range t).map fun i => day i ω) : ℝ)} ≤ ENNReal.ofReal (1 / 20) := by
  refine (measure_mono ?_).trans
    (lowerBound_valid ℱ hm (fun i ω => ?_) one_half_pos one_half_lt_one (by norm_num))
  · rintro ω ⟨t, ht⟩
    exact ⟨t, ht.trans (Exact.certifiedGain_le c (fun i => day i ω) t)⟩
  · rw [Exact.gainQ_correct]
    exact gain_bounded (by exact_mod_cast hc) _

#print axioms Exact.certifiedGain_valid_of_evidence

/-! Every argument of the auxiliary lemmas is one that was written: nothing was bound automatically. -/

#check @Exact.toReal_empty
#check @Exact.toReal_fade
#check @Exact.toReal_learn
#check @Exact.mulVec_of_solves
#check @Exact.log_twenty_le
#check @Exact.price_half_le
