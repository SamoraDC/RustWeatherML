import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure
import Mathlib.Probability.UniformOn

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

/-!
# If the hypothesis is true, nothing linear does better

The generating hypothesis: stations answer the same weather through shared directions; station `s` differs by a
coefficient vector `d` drawn before any data, and every observed hour adds noise with its own variance. Only second
moments are assumed (no Gaussian law). Under this hypothesis the forecast of the apprentice has the smallest expected
squared error among ALL linear uses of the same past, including the old filter with any regressors and weights and the
global model that ignores the station's past, and the uncertainty it states equals its true expected squared error.
Nothing here says that the hypothesis holds for the real atmosphere: that is measured with data, not proved.
-/

open MeasureTheory Matrix

namespace MasterApprentice

/-- The generating hypothesis for `n` past hours of one station. -/
structure World (p n : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) where
  /-- directions of the past hours -/
  dir : Fin n → Fin p → ℝ
  /-- noise variance of each past hour -/
  noise : Fin n → ℝ
  noise_pos : ∀ i, 0 < noise i
  /-- how the station differs from the common behaviour -/
  d : Fin p → Ω → ℝ
  /-- noise of the past hours -/
  e : Fin n → Ω → ℝ
  d_mem : ∀ k, MemLp (d k) 2 μ
  e_mem : ∀ i, MemLp (e i) 2 μ
  d_cov : ∀ j k, ∫ ω, d j ω * d k ω ∂μ = if j = k then 1 else 0
  e_cov : ∀ i j, ∫ ω, e i ω * e j ω ∂μ = if i = j then noise i else 0
  de_cov : ∀ k i, ∫ ω, d k ω * e i ω ∂μ = 0

namespace World

variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

/-- Residual seen at past hour `i`. -/
def resid (i : Fin n) (ω : Ω) : ℝ := (∑ k, W.dir i k * W.d k ω) + W.e i ω

/-- What a perfect knowledge of the station would add to the baseline for weather `φ`. -/
def truth (φ : Fin p → ℝ) (ω : Ω) : ℝ := ∑ k, φ k * W.d k ω

/-- Expected squared error of the linear rule that weights the past residuals by `a`. -/
noncomputable def mse (a : Fin n → ℝ) (φ : Fin p → ℝ) : ℝ :=
  ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ

/-- The hours as the apprentice stores them: weight = 1 / noise variance. -/
noncomputable def hours (ω : Ω) : List (Obs p) :=
  List.ofFn fun i => ⟨W.dir i, (W.noise i)⁻¹, W.resid i ω⟩

/-- Memory of the apprentice after those hours. -/
noncomputable def memory (ω : Ω) : Memory p := (W.hours ω).foldl Memory.learn Memory.empty

/-- The weights that the apprentice implicitly gives to the past residuals. -/
noncomputable def best (φ : Fin p → ℝ) (i : Fin n) : ℝ :=
  (W.noise i)⁻¹ * (W.dir i ⬝ᵥ (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ)

/-- Expected square of a combination of uncorrelated variables. -/
theorem integral_sq_sum {ι : Type*} [Fintype ι] [DecidableEq ι] {X : ι → Ω → ℝ} {v : ι → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (hcov : ∀ i j, ∫ ω, X i ω * X j ω ∂μ = if i = j then v i else 0) (c : ι → ℝ) :
    ∫ ω, (∑ i, c i * X i ω) ^ 2 ∂μ = ∑ i, v i * c i ^ 2 := by
  have hint : ∀ i j, Integrable (fun ω => c i * c j * (X i ω * X j ω)) μ := fun i j =>
    ((hX i).integrable_mul (hX j)).const_mul _
  have hsq : ∀ ω, (∑ i, c i * X i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (X i ω * X j ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hsq]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => hint i j]
  simp only [integral_const_mul, hcov, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

/-- Exact expected squared error of any linear rule. -/
theorem mse_eq (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = (∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2) + ∑ i, W.noise i * a i ^ 2 := by
  -- the error is a combination of the uncorrelated variables `d k` and `e i`
  have h := integral_sq_sum (X := Sum.elim W.d W.e) (v := Sum.elim (fun _ => 1) W.noise)
    (Sum.forall.2 ⟨W.d_mem, W.e_mem⟩)
    (by
      rintro (j | i) (k | l)
      · simpa using W.d_cov j k
      · simpa using W.de_cov j l
      · simpa [mul_comm] using W.de_cov k i
      · simpa using W.e_cov i l)
    (Sum.elim (fun k => (∑ i, a i * W.dir i k) - φ k) a)
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, one_mul] at h
  rw [← h, mse]
  congr 1 with ω
  congr 1
  simp only [resid, truth, mul_add, Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum,
    Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  ring

/-- What the apprentice stores after the past hours: their weighted normal equations. -/
theorem memory_eq (ω : Ω) :
    W.memory ω = ⟨∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j),
      ∑ j, ((W.noise j)⁻¹ * W.resid j ω) • W.dir j⟩ := by
  have h : ∀ (l : List (Obs p)) (m : Memory p), l.foldl Memory.learn m =
      ⟨m.S + (l.map fun o => o.weight • vecMulVec o.dir o.dir).sum,
        m.b + (l.map fun o => (o.weight * o.resid) • o.dir).sum⟩ := by
    intro l
    induction l with
    | nil => intro m; simp only [List.foldl_nil, List.map_nil, List.sum_nil, add_zero]
    | cons o l ih => intro m; simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih, Memory.learn, add_assoc]
  simp only [memory, hours, h, Memory.empty, List.map_ofFn, List.sum_ofFn, Function.comp_apply, zero_add]

/-- The system solved by the apprentice is positive definite, hence invertible. -/
theorem precision_posDef : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  PosDef.one.add_posSemidef <| posSemidef_sum _ fun j _ =>
    (by simpa using posSemidef_vecMulVec_self_star (W.dir j) : (vecMulVec (W.dir j) (W.dir j)).PosSemidef).smul
      (inv_nonneg.2 (W.noise_pos j).le)

/-- A forecast with any gain matrix `G` is a linear rule on what it accumulates. -/
theorem gain_eq_sum {q : ℕ} (G : Matrix (Fin q) (Fin q) ℝ) (ψ₀ : Fin q → ℝ) (ψ : Fin n → Fin q → ℝ)
    (c : Fin n → ℝ) : ψ₀ ⬝ᵥ G *ᵥ (∑ i, c i • ψ i) = ∑ i, c i * (ψ₀ ⬝ᵥ G *ᵥ ψ i) := by
  simp only [mulVec_sum, mulVec_smul, dotProduct_sum, dotProduct_smul, smul_eq_mul]

/-- The correction of the apprentice is the linear rule `best`. -/
theorem apprentice_eq_best (φ : Fin p → ℝ) (ω : Ω) :
    φ ⬝ᵥ (W.memory ω).coef = ∑ i, W.best φ i * W.resid i ω := by
  have hsymm := W.precision_posDef.isHermitian.inv.eq
  rw [conjTranspose_eq_transpose_of_trivial] at hsymm
  rw [memory_eq, Memory.coef, gain_eq_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [best, dotProduct_mulVec, ← mulVec_transpose, hsymm, dotProduct_comm]
  ring

/-- What the weights `best` leave unexplained of `φ` is `(1 + S)⁻¹ φ`. -/
theorem best_gap (φ : Fin p → ℝ) (k : Fin p) :
    (∑ i, W.best φ i * W.dir i k) - φ k =
      -((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k := by
  have h : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)) *ᵥ
      ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) = φ := by
    rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 W.precision_posDef.isUnit), one_mulVec]
  have hk := congrFun h k
  rw [add_mulVec, one_mulVec, sum_mulVec] at hk
  simp only [Pi.add_apply, Finset.sum_apply, smul_mulVec, vecMulVec_mulVec, Pi.smul_apply, smul_eq_mul,
    MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op] at hk
  have hs : ∑ i, W.best φ i * W.dir i k = ∑ i, (W.noise i)⁻¹ * (W.dir i k *
      W.dir i ⬝ᵥ (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) :=
    Finset.sum_congr rfl fun i _ => by rw [best]; ring
  linarith

/-- Normal equations: at `best` the expected squared error has zero slope in every direction `c`. -/
theorem best_stationary (c : Fin n → ℝ) (φ : Fin p → ℝ) :
    (∑ k, (∑ i, c i * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k)) +
      ∑ i, W.noise i * c i * W.best φ i = 0 := by
  have h : ∀ i, W.noise i * c i * W.best φ i =
      ∑ k, c i * W.dir i k * ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k := fun i => by
    have := (W.noise_pos i).ne'
    simp only [mul_assoc, ← Finset.mul_sum]
    rw [best, dotProduct]
    field_simp
  simp only [best_gap, h, Finset.sum_mul, mul_neg, Finset.sum_neg_distrib]
  rw [Finset.sum_comm, neg_add_cancel]

/-- Completing the square: what any other rule loses against `best`. -/
theorem mse_eq_best_add (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = W.mse (W.best φ) φ +
      ((∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) ^ 2) + ∑ i, W.noise i * (a i - W.best φ i) ^ 2) := by
  have h₁ : ∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2 = (∑ k, ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2) +
      (∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) ^ 2) +
      2 * ∑ k, (∑ i, (a i - W.best φ i) * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_mul, Finset.sum_sub_distrib]
    ring
  have h₂ : ∑ i, W.noise i * a i ^ 2 = (∑ i, W.noise i * W.best φ i ^ 2) +
      (∑ i, W.noise i * (a i - W.best φ i) ^ 2) + 2 * ∑ i, W.noise i * (a i - W.best φ i) * W.best φ i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [mse_eq, mse_eq, h₁, h₂]
  linear_combination 2 * W.best_stationary (fun i => a i - W.best φ i) φ

/-- **Best linear use of the past**: no other weights have a smaller expected squared error. -/
theorem best_is_optimal (a : Fin n → ℝ) (φ : Fin p → ℝ) : W.mse (W.best φ) φ ≤ W.mse a φ := by
  rw [W.mse_eq_best_add a φ]
  exact le_add_of_nonneg_right <| add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) <|
    Finset.sum_nonneg fun i _ => mul_nonneg (W.noise_pos i).le (sq_nonneg _)

/-- ... and any rule with other weights is strictly worse. -/
theorem best_is_unique {a : Fin n → ℝ} {φ : Fin p → ℝ} (h : a ≠ W.best φ) : W.mse (W.best φ) φ < W.mse a φ := by
  obtain ⟨i, hi⟩ := Function.ne_iff.1 h
  rw [W.mse_eq_best_add a φ]
  exact lt_add_of_pos_right _ <| add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun _ _ => sq_nonneg _) <|
    Finset.sum_pos' (fun j _ => mul_nonneg (W.noise_pos j).le (sq_nonneg _))
      ⟨i, Finset.mem_univ i, mul_pos (W.noise_pos i) (sq_pos_of_ne_zero (sub_ne_zero.2 hi))⟩

/-- **The stated uncertainty is the true one.** -/
theorem stated_uncertainty_is_true (φ : Fin p → ℝ) (ω : Ω) : W.mse (W.best φ) φ = (W.memory ω).share φ := by
  have hk : ∀ k, φ k * ((1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j))⁻¹ *ᵥ φ) k =
      ((∑ i, W.best φ i * W.dir i k) - φ k) ^ 2 -
        (∑ i, W.best φ i * W.dir i k) * ((∑ i, W.best φ i * W.dir i k) - φ k) := fun k => by
    linear_combination φ k * W.best_gap φ k
  have hn : ∑ i, W.noise i * W.best φ i ^ 2 = ∑ i, W.noise i * W.best φ i * W.best φ i :=
    Finset.sum_congr rfl fun i _ => by ring
  rw [mse_eq, memory_eq, Memory.share, dotProduct, Finset.sum_congr rfl fun k _ => hk k, Finset.sum_sub_distrib, hn]
  linear_combination W.best_stationary (W.best φ) φ

/-- Never worse than the global model, which ignores the station's past. -/
theorem le_global_model (φ : Fin p → ℝ) (ω : Ω) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤ ∫ ω, (0 - W.truth φ ω) ^ 2 ∂μ := by
  simpa only [mse, apprentice_eq_best, Pi.zero_apply, zero_mul, Finset.sum_const_zero] using W.best_is_optimal 0 φ

/-- Never worse than the old hierarchical filter, whatever its `q` regressors `ψ`, their values `ψ₀` now, its weights
`v` and its prior covariance `C` were. -/
theorem le_old_filter {q : ℕ} (ψ : Fin n → Fin q → ℝ) (ψ₀ : Fin q → ℝ) (v : Fin n → ℝ)
    (C : Matrix (Fin q) (Fin q) ℝ) (φ : Fin p → ℝ) :
    ∫ ω, (φ ⬝ᵥ (W.memory ω).coef - W.truth φ ω) ^ 2 ∂μ ≤
    ∫ ω, (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ (∑ i, (v i * W.resid i ω) • ψ i) - W.truth φ ω) ^ 2 ∂μ := by
  have h := W.best_is_optimal (fun i => v i * (ψ₀ ⬝ᵥ (C + ∑ i, v i • vecMulVec (ψ i) (ψ i))⁻¹ *ᵥ ψ i)) φ
  simpa only [mse, apprentice_eq_best, gain_eq_sum, mul_right_comm] using h

end World

open ProbabilityTheory in
/-- **The hypothesis is not contradictory.** For any directions and any positive noise variances, toss one fair coin per
coefficient and one per hour: the signs, scaled by the standard deviations, form a world with exactly those directions
and variances on a finite probability space (`p = n = 1` is two independent signs). -/
theorem world_exists {p n : ℕ} (dir : Fin n → Fin p → ℝ) (noise : Fin n → ℝ) (h : ∀ i, 0 < noise i) :
    ∃ W : World p n (uniformOn (Set.univ : Set (Fin p ⊕ Fin n → Bool))), W.dir = dir ∧ W.noise = noise := by
  let s : Fin p ⊕ Fin n → ℝ := Sum.elim (fun _ => 1) fun i => √(noise i)
  let X : Fin p ⊕ Fin n → (Fin p ⊕ Fin n → Bool) → ℝ := fun i ω => s i * if ω i then 1 else -1
  have hX : ∀ i j, ∫ ω, X i ω * X j ω ∂(uniformOn Set.univ) = if i = j then s i * s i else 0 := by
    intro i j
    split_ifs with hij
    · have hsq : ∀ ω, X i ω * X j ω = s i * s i := fun ω => by
        subst hij
        simp only [X]
        split_ifs <;> ring
      simp [hsq]
    · -- tossing coin `i` the other way changes the sign of the product and keeps the probability
      rw [integral_fintype .of_finite]
      refine Finset.sum_involution (fun ω _ => Function.update ω i (!ω i)) (fun ω _ => ?_) (fun ω _ _ hω => ?_)
        (by simp) (by simp)
      · simp only [X, measureReal_def, uniformOn_univ, Function.update_of_ne (Ne.symm hij), Function.update_self]
        cases ω i <;> cases ω j <;> simp
      · simpa using congrFun hω i
  exact ⟨⟨dir, noise, h, fun k => X (.inl k), fun i => X (.inr i), fun _ => .of_discrete, fun _ => .of_discrete,
    fun j k => by simpa [s] using hX (.inl j) (.inl k),
    fun i j => by simpa [s, Real.mul_self_sqrt (h i).le] using hX (.inr i) (.inr j),
    fun k i => by simpa using hX (.inl k) (.inr i)⟩, rfl, rfl⟩

end MasterApprentice
