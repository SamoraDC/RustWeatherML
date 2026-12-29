import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic

/-!
# The apprentice: what a station remembers and how it forecasts

The master (a small shared network) turns the weather of an hour into a baseline `f`, a direction
`φ : Fin p → ℝ` and a weight `w ≥ 0`. A station keeps only a `p × p` matrix `S` and a vector `b`.
Every day it forgets a little (`γ`), adds the hours that were observed, and corrects the baseline by
`φ ⬝ᵥ (1 + S)⁻¹ *ᵥ b`. This file proves what that small recipe guarantees, for every sequence of observations.
-/

open Matrix

namespace MasterApprentice

variable {p : ℕ}

/-- One past hour of a station: direction, weight and residual (observation minus baseline). -/
structure Obs (p : ℕ) where
  dir : Fin p → ℝ
  weight : ℝ
  resid : ℝ

/-- Everything a station keeps between two days. -/
structure Memory (p : ℕ) where
  S : Matrix (Fin p) (Fin p) ℝ
  b : Fin p → ℝ

namespace Memory

/-- A station that has just been installed. -/
def empty : Memory p := ⟨0, 0⟩

/-- Learn one observed hour. -/
def learn (m : Memory p) (o : Obs p) : Memory p :=
  ⟨m.S + o.weight • vecMulVec o.dir o.dir, m.b + (o.weight * o.resid) • o.dir⟩

/-- One day of forgetting. -/
def fade (γ : ℝ) (m : Memory p) : Memory p := ⟨γ • m.S, γ • m.b⟩

/-- One day: forget, then learn its hours one by one. -/
def day (γ : ℝ) (m : Memory p) (hours : List (Obs p)) : Memory p := hours.foldl learn (m.fade γ)

/-- The memory after a list of days, starting from a new station. -/
def run (γ : ℝ) (days : List (List (Obs p))) : Memory p := days.foldl (day γ) empty

/-- The correction coefficients of the station. -/
noncomputable def coef (m : Memory p) : Fin p → ℝ := (1 + m.S)⁻¹ *ᵥ m.b

/-- Part of the forecast variance that comes from not knowing the station yet. -/
noncomputable def share (m : Memory p) (φ : Fin p → ℝ) : ℝ := φ ⬝ᵥ (1 + m.S)⁻¹ *ᵥ φ

/-- The forecast: baseline of the master plus the correction of the apprentice. -/
noncomputable def forecast (m : Memory p) (f : ℝ) (φ : Fin p → ℝ) : ℝ := f + φ ⬝ᵥ m.coef

end Memory

open Memory

/-- Weighted normal equations of one day. -/
def gram (hours : List (Obs p)) : Matrix (Fin p) (Fin p) ℝ :=
  (hours.map fun o => o.weight • vecMulVec o.dir o.dir).sum

def rhs (hours : List (Obs p)) : Fin p → ℝ := (hours.map fun o => (o.weight * o.resid) • o.dir).sum

/-- Every weight in the history is non-negative. -/
def NonnegWeights (days : List (List (Obs p))) : Prop := ∀ hours ∈ days, ∀ o ∈ hours, 0 ≤ o.weight

/-- The objective the apprentice minimises: old days count less, and coefficients far from the
common behaviour of all stations are penalised. -/
def loss (γ : ℝ) (days : List (List (Obs p))) (d : Fin p → ℝ) : ℝ :=
  d ⬝ᵥ d + ∑ i : Fin days.length,
    γ ^ (days.length - 1 - (i : ℕ)) * ((days.get i).map fun o => o.weight * (o.resid - o.dir ⬝ᵥ d) ^ 2).sum

/-- Auxiliary: learning a list of hours adds its weighted normal equations to the memory. -/
lemma foldl_learn (hours : List (Obs p)) (m : Memory p) :
    hours.foldl learn m = ⟨m.S + gram hours, m.b + rhs hours⟩ := by
  induction hours generalizing m with
  | nil => simp [gram, rhs]
  | cons o hours ih => simp [ih, learn, gram, rhs, add_assoc]

/-- Auxiliary: one more day multiplies the old memory by `γ` and adds the normal equations of that day. -/
lemma run_concat (γ : ℝ) (days : List (List (Obs p))) (today : List (Obs p)) :
    run γ (days ++ [today]) =
      ⟨γ • (run γ days).S + gram today, γ • (run γ days).b + rhs today⟩ := by
  simp [run, day, fade, foldl_learn]

/-- Auxiliary: an age-weighted sum over one more day is `γ` times the old sum plus the term of that day. -/
lemma sum_age_concat {E : Type*} [AddCommMonoid E] [Module ℝ E] (γ : ℝ) (days : List (List (Obs p)))
    (today : List (Obs p)) (F : List (Obs p) → E) :
    ∑ i : Fin (days ++ [today]).length,
        γ ^ ((days ++ [today]).length - 1 - (i : ℕ)) • F ((days ++ [today]).get i) =
      γ • ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • F (days.get i) + F today := by
  have hlen : days.length + 1 = (days ++ [today]).length := by simp
  rw [← Fin.sum_congr' _ hlen, Fin.sum_univ_castSucc, Finset.smul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    have hage : days.length - (i : ℕ) = days.length - 1 - (i : ℕ) + 1 := by omega
    simp [hage, pow_succ', smul_smul]
  · simp

/-- **Daily update = full recomputation.** Storing `S, b` and updating them once a day gives exactly
the same memory as recomputing everything from the whole archive with age weights `γ ^ age`. -/
theorem run_eq_batch (γ : ℝ) (days : List (List (Obs p))) :
    (run γ days).S = ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • gram (days.get i) ∧
    (run γ days).b = ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • rhs (days.get i) := by
  induction days using List.reverseRecOn with
  | nil => simp [run, empty]
  | append_singleton days today ih =>
    rw [sum_age_concat γ days today gram, sum_age_concat γ days today rhs, ← ih.1, ← ih.2, run_concat]
    exact ⟨rfl, rfl⟩

/-- Auxiliary: the normal matrix of one day is positive semidefinite. -/
lemma gram_posSemidef {hours : List (Obs p)} (hw : ∀ o ∈ hours, 0 ≤ o.weight) :
    (gram hours).PosSemidef := by
  induction hours with
  | nil => simpa [gram] using PosSemidef.zero
  | cons o hours ih =>
    rw [List.forall_mem_cons] at hw
    simpa [gram] using ((posSemidef_vecMulVec_self_star o.dir).smul hw.1).add (ih hw.2)

/-- The remembered matrix is always positive semidefinite. -/
theorem run_posSemidef {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (run γ days).S.PosSemidef := by
  rw [(run_eq_batch γ days).1]
  exact posSemidef_sum _ fun i _ =>
    (gram_posSemidef (hw _ (List.get_mem days i))).smul (pow_nonneg hγ _)

/-- Auxiliary: the prior `1` makes any positive semidefinite memory positive definite. -/
lemma one_add_posDef {S : Matrix (Fin p) (Fin p) ℝ} (hS : S.PosSemidef) : (1 + S).PosDef :=
  PosDef.one.add_posSemidef hS

/-- **The system can always be solved**: `1 + S` is positive definite whatever was observed, so the
production code never divides by zero. -/
theorem system_posDef {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (1 + (run γ days).S).PosDef := by
  exact one_add_posDef (run_posSemidef hγ hw)

/-- Auxiliary: `A⁻¹ *ᵥ v` really solves the linear system when `A` is positive definite. -/
lemma mulVec_inv_mulVec {A : Matrix (Fin p) (Fin p) ℝ} (hA : A.PosDef) (v : Fin p → ℝ) :
    A *ᵥ (A⁻¹ *ᵥ v) = v := by
  rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det A).1 hA.isUnit), one_mulVec]

/-- Auxiliary: the coefficients of a station solve its linear system `(1 + S) d = b`. -/
lemma mulVec_coef {m : Memory p} (hS : m.S.PosSemidef) : (1 + m.S) *ᵥ m.coef = m.b :=
  mulVec_inv_mulVec (one_add_posDef hS) _

/-- Auxiliary: a symmetric matrix can be moved to the other side of a dot product. -/
lemma dotProduct_mulVec_symm {A : Matrix (Fin p) (Fin p) ℝ} (hA : A.IsHermitian) (x y : Fin p → ℝ) :
    x ⬝ᵥ A *ᵥ y = y ⬝ᵥ A *ᵥ x := by
  rw [dotProduct_mulVec, ← mulVec_transpose, (isHermitian_iff_isSymm.1 hA).eq, dotProduct_comm]

/-- Auxiliary: the squared error of one day is a quadratic function of the coefficients. -/
lemma day_loss_eq (hours : List (Obs p)) (d : Fin p → ℝ) :
    (hours.map fun o => o.weight * (o.resid - o.dir ⬝ᵥ d) ^ 2).sum =
      d ⬝ᵥ gram hours *ᵥ d - 2 * (d ⬝ᵥ rhs hours) + (hours.map fun o => o.weight * o.resid ^ 2).sum := by
  induction hours with
  | nil => simp [gram, rhs]
  | cons o hours ih =>
    have hG : gram (o :: hours) = o.weight • vecMulVec o.dir o.dir + gram hours := by simp [gram]
    have hr : rhs (o :: hours) = (o.weight * o.resid) • o.dir + rhs hours := by simp [rhs]
    rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ih, hG, hr]
    simp only [add_mulVec, smul_mulVec, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_add, dotProduct_smul,
      smul_eq_mul, dotProduct_comm d o.dir]
    ring

/-- Auxiliary: the objective is `d ⬝ᵥ (1 + S) *ᵥ d - 2 * (d ⬝ᵥ b)` plus a term that does not depend on `d`. -/
lemma loss_eq (γ : ℝ) (days : List (List (Obs p))) (d : Fin p → ℝ) :
    loss γ days d = d ⬝ᵥ (1 + (run γ days).S) *ᵥ d - 2 * (d ⬝ᵥ (run γ days).b) +
      ∑ i : Fin days.length,
        γ ^ (days.length - 1 - (i : ℕ)) * ((days.get i).map fun o => o.weight * o.resid ^ 2).sum := by
  rw [(run_eq_batch γ days).1, (run_eq_batch γ days).2]
  simp only [loss, day_loss_eq, add_mulVec, one_mulVec, sum_mulVec, smul_mulVec, dotProduct_add, dotProduct_sum,
    dotProduct_smul, smul_eq_mul, mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    Finset.mul_sum, mul_left_comm (2 : ℝ)]
  ring

/-- **The closed form is the unique optimum** of the stated objective: any other coefficients are strictly worse. -/
theorem coef_unique_minimiser {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days)
    {d : Fin p → ℝ} (hd : d ≠ (run γ days).coef) : loss γ days (run γ days).coef < loss γ days d := by
  have hA := system_posDef hγ hw
  have hpos := hA.dotProduct_mulVec_pos (sub_ne_zero.2 hd)
  have hsymm := dotProduct_mulVec_symm hA.isHermitian (run γ days).coef d
  simp only [star_trivial, mulVec_sub, dotProduct_sub, sub_dotProduct] at hpos
  rw [loss_eq γ days d, loss_eq γ days (run γ days).coef, ← mulVec_coef (run_posSemidef hγ hw)]
  linarith

/-- Auxiliary: multiplying by `1 + S` never shortens a vector. -/
lemma dotProduct_self_le_one_add {S : Matrix (Fin p) (Fin p) ℝ} (hS : S.PosSemidef) (x : Fin p → ℝ) :
    x ⬝ᵥ x ≤ ((1 + S) *ᵥ x) ⬝ᵥ ((1 + S) *ᵥ x) := by
  have h₁ : 0 ≤ x ⬝ᵥ S *ᵥ x := by simpa using hS.dotProduct_mulVec_nonneg x
  have h₂ : 0 ≤ (S *ᵥ x) ⬝ᵥ (S *ᵥ x) := by simpa using dotProduct_star_self_nonneg (S *ᵥ x)
  simp only [add_mulVec, one_mulVec, add_dotProduct, dotProduct_add, dotProduct_comm (S *ᵥ x) x]
  linarith

/-- The correction is bounded by the evidence: it can never explode. -/
theorem coef_bounded {m : Memory p} (hS : m.S.PosSemidef) : m.coef ⬝ᵥ m.coef ≤ m.b ⬝ᵥ m.b := by
  simpa only [mulVec_coef hS] using dotProduct_self_le_one_add hS m.coef

/-- **Certificate.** For any candidate `d` produced by any program, in any arithmetic, the exact residual of
the linear system bounds its distance to the true coefficients. Checking a result is cheap and proved sound. -/
theorem certificate {m : Memory p} (hS : m.S.PosSemidef) (d : Fin p → ℝ) :
    (d - m.coef) ⬝ᵥ (d - m.coef) ≤ ((1 + m.S) *ᵥ d - m.b) ⬝ᵥ ((1 + m.S) *ᵥ d - m.b) := by
  simpa only [mulVec_sub, mulVec_coef hS] using dotProduct_self_le_one_add hS (d - m.coef)

theorem share_nonneg {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) : 0 ≤ m.share φ := by
  simpa [share] using (one_add_posDef hS).posSemidef.inv.dotProduct_mulVec_nonneg φ

/-- Auxiliary: adding positive semidefinite evidence `T` to the memory never increases the variance share. -/
lemma share_add_le {S T : Matrix (Fin p) (Fin p) ℝ} (hS : S.PosSemidef) (hT : T.PosSemidef) (φ : Fin p → ℝ) :
    φ ⬝ᵥ (1 + (S + T))⁻¹ *ᵥ φ ≤ φ ⬝ᵥ (1 + S)⁻¹ *ᵥ φ := by
  have hA := one_add_posDef hS
  set x := (1 + S)⁻¹ *ᵥ φ
  set y := (1 + (S + T))⁻¹ *ᵥ φ
  have hx : (1 + S) *ᵥ x = φ := mulVec_inv_mulVec hA φ
  have hy : (1 + S) *ᵥ y + T *ᵥ y = φ := by
    rw [← add_mulVec, add_assoc]
    exact mulVec_inv_mulVec (one_add_posDef (hS.add hT)) φ
  have hTy : 0 ≤ y ⬝ᵥ T *ᵥ y := by simpa using hT.dotProduct_mulVec_nonneg y
  have hsq : 0 ≤ (x - y) ⬝ᵥ (1 + S) *ᵥ (x - y) := by
    simpa using hA.posSemidef.dotProduct_mulVec_nonneg (x - y)
  have hyφ : y ⬝ᵥ (1 + S) *ᵥ y + y ⬝ᵥ T *ᵥ y = φ ⬝ᵥ y := by
    rw [← dotProduct_add, hy, dotProduct_comm]
  have hsymm := dotProduct_mulVec_symm hA.isHermitian x y
  simp only [mulVec_sub, dotProduct_sub, sub_dotProduct, hsymm, hx, dotProduct_comm _ φ] at hsq
  linarith

/-- A station with history is never more uncertain than a brand new one. -/
theorem share_le_new_station {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) :
    m.share φ ≤ (empty : Memory p).share φ := by
  simpa [share, empty] using share_add_le PosSemidef.zero hS φ

/-- **More data never hurts**: learning one more hour never increases the station part of the uncertainty,
in any weather direction `φ`. -/
theorem share_learn_le {m : Memory p} (hS : m.S.PosSemidef) {o : Obs p} (ho : 0 ≤ o.weight) (φ : Fin p → ℝ) :
    (m.learn o).share φ ≤ m.share φ := by
  exact share_add_le hS ((posSemidef_vecMulVec_self_star o.dir).smul ho) φ

/-- Forecast issued for day `D`. The memory holds days `0 .. D-2`: later days are not known at issue time. -/
noncomputable def issue (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) : ℝ :=
  (run γ (days.take (D - 1))).forecast f φ

/-- **No look-ahead**: two histories that agree up to day `D-2` give the same forecast for day `D`,
whatever happens from day `D-1` on. -/
theorem causal (γ : ℝ) {days days' : List (List (Obs p))} {D : ℕ}
    (h : ∀ i < D - 1, days[i]? = days'[i]?) (f : ℝ) (φ : Fin p → ℝ) :
    issue γ days D f φ = issue γ days' D f φ := by
  have htake : days.take (D - 1) = days'.take (D - 1) := by
    refine List.ext_getElem? fun i => ?_
    rw [List.getElem?_take, List.getElem?_take]
    split_ifs with hi
    · exact h i hi
    · rfl
  rw [issue, issue, htake]

/-- A city without any history gets exactly the forecast of the master. -/
theorem new_city_gets_master (γ f : ℝ) (φ : Fin p → ℝ) (D : ℕ) : issue γ [] D f φ = f := by
  simp [issue, run, forecast, coef, empty]

/-- The global network is the special case without directions. -/
theorem global_model_is_special_case (m : Memory 0) (f : ℝ) (φ : Fin 0 → ℝ) : m.forecast f φ = f := by
  simp [forecast, dotProduct]

/-- The state after one more day depends only on the stored state and on that day. -/
theorem run_append (γ : ℝ) (days : List (List (Obs p))) (today : List (Obs p)) :
    run γ (days ++ [today]) = (run γ days).day γ today := by
  simp [run]

end MasterApprentice
#print axioms MasterApprentice.run_eq_batch
#print axioms MasterApprentice.run_posSemidef
#print axioms MasterApprentice.system_posDef
#print axioms MasterApprentice.coef_unique_minimiser
#print axioms MasterApprentice.coef_bounded
#print axioms MasterApprentice.certificate
#print axioms MasterApprentice.share_nonneg
#print axioms MasterApprentice.share_le_new_station
#print axioms MasterApprentice.share_learn_le
#print axioms MasterApprentice.causal
#print axioms MasterApprentice.new_city_gets_master
#print axioms MasterApprentice.global_model_is_special_case
#print axioms MasterApprentice.run_append
#print axioms MasterApprentice.foldl_learn
#print axioms MasterApprentice.run_concat
#print axioms MasterApprentice.sum_age_concat
#print axioms MasterApprentice.gram_posSemidef
#print axioms MasterApprentice.one_add_posDef
#print axioms MasterApprentice.mulVec_inv_mulVec
#print axioms MasterApprentice.mulVec_coef
#print axioms MasterApprentice.dotProduct_mulVec_symm
#print axioms MasterApprentice.day_loss_eq
#print axioms MasterApprentice.loss_eq
#print axioms MasterApprentice.dotProduct_self_le_one_add
#print axioms MasterApprentice.share_add_le

namespace MasterApprentice
open Matrix Memory
/-- Forgetting (`0 ≤ γ ≤ 1`) can only increase the variance share. -/
theorem share_le_fade {p : ℕ} {γ : ℝ} (h0 : 0 ≤ γ) (h1 : γ ≤ 1) {m : Memory p} (hS : m.S.PosSemidef)
    (φ : Fin p → ℝ) : m.share φ ≤ (m.fade γ).share φ := by
  have h := share_add_le (hS.smul h0) (hS.smul (sub_nonneg.2 h1)) φ
  rwa [← add_smul, add_sub_cancel, one_smul] at h
/-- A concrete day without observations that strictly increases the share: `1/2 < 2/3`. -/
example : (⟨1, 0⟩ : Memory 1).share 1 = 1 / 2 ∧ ((⟨1, 0⟩ : Memory 1).day (1 / 2) []).share 1 = 2 / 3 := by
  constructor <;> simp [share, day, fade, Matrix.inv_def, Matrix.det_fin_one, dotProduct, mulVec] <;> norm_num
end MasterApprentice
