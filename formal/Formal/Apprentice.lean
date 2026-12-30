import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic

/-!
# The apprentice: what a station remembers and how it forecasts

The master is a small network shared by all stations. For one hour it reads the forecasts of the weather models, the
clock and the station's own recent errors, and returns a baseline `f`, a direction `φ : Fin p → ℝ` and a noise size
`σ`. A station keeps only a `p × p` matrix `S` and a vector `b`. Every day it forgets a little (`γ`) and adds the hours
that were observed, each with weight `w = κ / σ²` (a third of it when there is a row for every hour instead of every
three). Its forecast is `f + φ ⬝ᵥ (1 + S)⁻¹ *ᵥ b` and the variance it states is `σ² + φ ⬝ᵥ (1 + S)⁻¹ *ᵥ φ`, in the
units of the network.

The theorems hold for every sequence of observations. They are about this recipe in exact arithmetic, with `f`, `φ` and
`w` taken as given. None of them says that a forecast will be right. Outside all of them:
* rounding, overflow and invalid readings in the Rust code, which is compared with exact programs by random tests;
* the training of the network, and where its inputs come from;
* what is done after the correction, such as the average with another model.

The update is tempered: the learned `κ` is about 0.24, while the equation `y = f + φ ⬝ᵥ d + σ e` with independent hours
asks for 1. So the coefficients are not the exact posterior of that equation.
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

/-- One day: forget, then learn its hours one by one. A day without observations is an empty list. -/
def day (γ : ℝ) (m : Memory p) (hours : List (Obs p)) : Memory p := hours.foldl learn (m.fade γ)

/-- The memory after a list of days, starting from a new station. -/
def run (γ : ℝ) (days : List (List (Obs p))) : Memory p := days.foldl (day γ) empty

/-- The correction coefficients of the station. -/
noncomputable def coef (m : Memory p) : Fin p → ℝ := (1 + m.S)⁻¹ *ᵥ m.b

/-- Part of the forecast variance that comes from not knowing the station yet. -/
noncomputable def share (m : Memory p) (φ : Fin p → ℝ) : ℝ := φ ⬝ᵥ (1 + m.S)⁻¹ *ᵥ φ

/-- The variance stated with a forecast: noise of the hour plus `share`. `World.new_hour_error` says in which idealised
world it is the true one. -/
noncomputable def variance (m : Memory p) (σ : ℝ) (φ : Fin p → ℝ) : ℝ := σ ^ 2 + m.share φ

/-- The forecast: baseline of the master plus the correction of the apprentice. -/
noncomputable def forecast (m : Memory p) (f : ℝ) (φ : Fin p → ℝ) : ℝ := f + φ ⬝ᵥ m.coef

end Memory

open Memory

/-- Weighted normal equations of one day: the matrix. -/
def gram (hours : List (Obs p)) : Matrix (Fin p) (Fin p) ℝ :=
  (hours.map fun o => o.weight • vecMulVec o.dir o.dir).sum

/-- Weighted normal equations of one day: the right-hand side. -/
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
the same memory as recomputing everything from the whole archive with age weights `γ ^ age`.
Does not say: that a stored memory outlives the network. After a new training the directions are different, and `S` and
`b` must be rebuilt. -/
theorem run_eq_batch (γ : ℝ) (days : List (List (Obs p))) :
    (run γ days).S = ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • gram (days.get i) ∧
    (run γ days).b = ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) • rhs (days.get i) := by
  induction days using List.reverseRecOn with
  | nil => simp [run, empty]
  | append_singleton days today ih =>
    rw [sum_age_concat γ days today gram, sum_age_concat γ days today rhs, ← ih.1, ← ih.2, run_concat]
    exact ⟨rfl, rfl⟩

/-- A day without observations still forgets, so a program must not skip it. -/
theorem run_day_without_data (γ : ℝ) (days : List (List (Obs p))) : run γ (days ++ [[]]) = (run γ days).fade γ := by
  simp [run, day]

/-- The whole archive as one list of hours, with the weight of each hour multiplied by `γ ^ age`. -/
def aged (γ : ℝ) (days : List (List (Obs p))) : List (Obs p) :=
  (days.mapIdx fun i hours => hours.map fun o => { o with weight := γ ^ (days.length - 1 - i) * o.weight }).flatten

/-- Auxiliary: multiplying the weights of a list of hours by `c` multiplies its normal equations by `c`. -/
lemma gram_rhs_scale (c : ℝ) (hours : List (Obs p)) :
    gram (hours.map fun o => { o with weight := c * o.weight }) = c • gram hours ∧
      rhs (hours.map fun o => { o with weight := c * o.weight }) = c • rhs hours := by
  constructor <;> simp [gram, rhs, List.smul_sum, Function.comp_def, smul_smul, mul_assoc]

/-- Auxiliary: the normal equations of a list of days are the sums of those of each day. -/
lemma gram_rhs_flatten (days : List (List (Obs p))) :
    gram days.flatten = (days.map gram).sum ∧ rhs days.flatten = (days.map rhs).sum := by
  constructor <;> simp only [gram, rhs, List.map_flatten, List.sum_flatten, List.map_map] <;> rfl

/-- **Forgetting = weights that age.** Fading the memory every day is the same as never forgetting and multiplying the
weight of every hour by `γ ^ age`. It is `run_eq_batch` again, hour by hour: the form that `Optimality.lean` needs.
Does not say: that this is the best way to follow a station that changes. -/
theorem run_eq_aged (γ : ℝ) (days : List (List (Obs p))) : run γ days = (aged γ days).foldl learn empty := by
  rw [foldl_learn, aged, (gram_rhs_flatten _).1, (gram_rhs_flatten _).2]
  simp only [List.mapIdx_eq_ofFn, List.map_ofFn, List.sum_ofFn, Function.comp_apply, (gram_rhs_scale _ _).1,
    (gram_rhs_scale _ _).2, empty, zero_add]
  exact congrArg₂ Memory.mk (run_eq_batch γ days).1 (run_eq_batch γ days).2

/-- Auxiliary: the normal matrix of one day is positive semidefinite. -/
lemma gram_posSemidef {hours : List (Obs p)} (hw : ∀ o ∈ hours, 0 ≤ o.weight) :
    (gram hours).PosSemidef := by
  induction hours with
  | nil => simpa [gram] using PosSemidef.zero
  | cons o hours ih =>
    rw [List.forall_mem_cons] at hw
    simpa [gram] using ((posSemidef_vecMulVec_self_star o.dir).smul hw.1).add (ih hw.2)

/-- The remembered matrix is always positive semidefinite.
Does not say: that the rounded matrix kept by the Rust code is. -/
theorem run_posSemidef {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (run γ days).S.PosSemidef := by
  rw [(run_eq_batch γ days).1]
  exact posSemidef_sum _ fun i _ =>
    (gram_posSemidef (hw _ (List.get_mem days i))).smul (pow_nonneg hγ _)

/-- Auxiliary: the prior `1` makes any positive semidefinite memory positive definite. -/
lemma one_add_posDef {S : Matrix (Fin p) (Fin p) ℝ} (hS : S.PosSemidef) : (1 + S).PosDef :=
  PosDef.one.add_posSemidef hS

/-- **The system always has exactly one solution**: `1 + S` is positive definite whatever was observed.
Does not say: that the production code can never fail. Rounding can spoil a factorisation, and one invalid reading (NaN)
would stay in `b` for ever; real numbers have neither problem. -/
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

/-- **The closed form is the unique optimum** of the stated objective: any other coefficients are strictly worse.
Does not say: that these coefficients are the best for future hours, or for the absolute error that scores the
forecasts. The objective looks at the past and squares the errors. -/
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

/-- The coefficients, as a vector, are never longer than `b`.
Does not say: that they are small. `b` grows with the number and the size of the residuals, without limit. -/
theorem coef_bounded {m : Memory p} (hS : m.S.PosSemidef) : m.coef ⬝ᵥ m.coef ≤ m.b ⬝ᵥ m.b := by
  simpa only [mulVec_coef hS] using dotProduct_self_le_one_add hS m.coef

/-- **Certificate.** For any candidate `d`, whatever program produced it, the exact residual of the linear system bounds
its distance to the true coefficients.
Does not say: anything about a residual that was itself computed with rounding, like the one printed by the Rust code.
That number is a good test, not a proof. -/
theorem certificate {m : Memory p} (hS : m.S.PosSemidef) (d : Fin p → ℝ) :
    (d - m.coef) ⬝ᵥ (d - m.coef) ≤ ((1 + m.S) *ᵥ d - m.b) ⬝ᵥ ((1 + m.S) *ᵥ d - m.b) := by
  simpa only [mulVec_sub, mulVec_coef hS] using dotProduct_self_le_one_add hS (d - m.coef)

/-- Auxiliary: whatever solves the system of a station is its vector of coefficients. -/
lemma eq_coef {m : Memory p} (hS : m.S.PosSemidef) {d : Fin p → ℝ} (h : (1 + m.S) *ᵥ d = m.b) : d = m.coef := by
  have hc := certificate hS d
  rw [h, sub_self, zero_dotProduct] at hc
  have h0 : 0 ≤ (d - m.coef) ⬝ᵥ (d - m.coef) := by simpa using dotProduct_star_self_nonneg (d - m.coef)
  exact sub_eq_zero.1 (dotProduct_self_eq_zero.1 (le_antisymm hc h0))

/-- The part of the variance that comes from the station is never negative.
Does not say: that it is the right size. -/
theorem share_nonneg {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) : 0 ≤ m.share φ := by
  simpa [share] using (one_add_posDef hS).posSemidef.inv.dotProduct_mulVec_nonneg φ

/-- The stated variance is never below the noise of the hour.
Does not say: that it is the right size. That is checked with data. -/
theorem noise_le_variance {m : Memory p} (hS : m.S.PosSemidef) (σ : ℝ) (φ : Fin p → ℝ) : σ ^ 2 ≤ m.variance σ φ :=
  le_add_of_nonneg_right (share_nonneg hS φ)

/-- Auxiliary: any coefficients cost at least their own squared length. -/
lemma dotProduct_self_le_loss {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days)
    (d : Fin p → ℝ) : d ⬝ᵥ d ≤ loss γ days d := by
  refine le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => mul_nonneg (pow_nonneg hγ _) (List.sum_nonneg ?_))
  intro x hx
  obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
  exact mul_nonneg (hw _ (List.get_mem days i) o ho) (sq_nonneg _)

/-- **How large can the coefficients get?** Their squared length is at most a quarter of `loss γ days 0`, the discounted
and weighted sum of the squared past errors of the baseline. The constant is the best one (`coef_le_loss_zero_tight`).
Does not say: that a wrong reading does little harm. The bound grows with the reading, without limit
(`Limits.outlier`). -/
theorem coef_le_loss_zero {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days) :
    (run γ days).coef ⬝ᵥ (run γ days).coef ≤ loss γ days 0 / 4 := by
  -- the objective is symmetric around its optimum, so `0` and twice the optimum cost the same
  have hsymm : loss γ days ((2 : ℝ) • (run γ days).coef) = loss γ days 0 := by
    rw [loss_eq, loss_eq, ← mulVec_coef (run_posSemidef hγ hw)]
    simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, mulVec_zero, dotProduct_zero,
      zero_dotProduct]
    ring
  have h := dotProduct_self_le_loss hγ hw ((2 : ℝ) • (run γ days).coef)
  simp only [hsymm, dotProduct_smul, smul_dotProduct, smul_eq_mul] at h
  linarith

/-- One hour with weight 1 and direction 1 reaches the bound of `coef_le_loss_zero`, whatever its residual. -/
theorem coef_le_loss_zero_tight (γ r : ℝ) :
    (run γ [[(⟨1, 1, r⟩ : Obs 1)]]).coef ⬝ᵥ (run γ [[⟨1, 1, r⟩]]).coef = loss γ [[(⟨1, 1, r⟩ : Obs 1)]] 0 / 4 := by
  simp [run, day, fade, learn, empty, coef, loss, dotProduct, mulVec, vecMulVec]
  ring

/-- **How large can the correction get?** Its square is at most `share` times the same sum of squared past errors. This
bound need not grow with the number of hours, because `share` falls as they accumulate.
Does not say: that the correction is right, or that it helps. -/
theorem correction_sq_le {γ : ℝ} (hγ : 0 ≤ γ) {days : List (List (Obs p))} (hw : NonnegWeights days)
    (φ : Fin p → ℝ) : (φ ⬝ᵥ (run γ days).coef) ^ 2 ≤ (run γ days).share φ * loss γ days 0 := by
  have hS := run_posSemidef hγ hw
  have hA := one_add_posDef hS
  set d := (run γ days).coef
  set u := (1 + (run γ days).S)⁻¹ *ᵥ φ with hu
  have hAu : (1 + (run γ days).S) *ᵥ u = φ := mulVec_inv_mulVec hA φ
  have hAd : (1 + (run γ days).S) *ᵥ d = (run γ days).b := mulVec_coef hS
  have hud : u ⬝ᵥ (run γ days).b = φ ⬝ᵥ d := by
    rw [← hAd, dotProduct_mulVec_symm hA.isHermitian, hAu, dotProduct_comm]
  -- Cauchy-Schwarz for the matrix `1 + S`: a parabola that is never negative has no positive discriminant
  have hdisc : discrim (φ ⬝ᵥ u) (-2 * (φ ⬝ᵥ d)) (d ⬝ᵥ (run γ days).b) ≤ 0 := by
    refine discrim_le_zero fun t => ?_
    have h : 0 ≤ (t • u - d) ⬝ᵥ (1 + (run γ days).S) *ᵥ (t • u - d) := by
      simpa using hA.posSemidef.dotProduct_mulVec_nonneg (t • u - d)
    simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
      hAu, hAd, hud, dotProduct_comm d φ, dotProduct_comm u φ] at h
    linarith
  have hloss : d ⬝ᵥ (run γ days).b ≤ loss γ days 0 := by
    have h : 0 ≤ loss γ days d := by
      simpa using (dotProduct_star_self_nonneg d).trans (by simpa using dotProduct_self_le_loss hγ hw d)
    have h0 := loss_eq γ days 0
    rw [loss_eq, hAd] at h
    simp only [mulVec_zero, dotProduct_zero, zero_dotProduct] at h0
    linarith
  have hs := mul_le_mul_of_nonneg_left hloss (share_nonneg hS φ)
  rw [discrim] at hdisc
  rw [share, ← hu] at hs ⊢
  linarith

/-- **The effect of one hour.** The coefficients move along a single direction, in proportion to the surprise: what was
observed minus what the station already expected.
Does not say: that the move is an improvement. The surprise has no limit, so a wrong reading moves them as far as it
asks (`Limits.outlier`). -/
theorem coef_learn {m : Memory p} (hS : m.S.PosSemidef) {o : Obs p} (ho : 0 ≤ o.weight) :
    (m.learn o).coef = m.coef +
      (o.weight * (o.resid - o.dir ⬝ᵥ m.coef) / (1 + o.weight * m.share o.dir)) • ((1 + m.S)⁻¹ *ᵥ o.dir) := by
  have hpos : 0 < 1 + o.weight * m.share o.dir := by linarith [mul_nonneg ho (share_nonneg hS o.dir)]
  refine (eq_coef (hS.add ((posSemidef_vecMulVec_self_star o.dir).smul ho)) ?_).symm
  simp only [learn, ← add_assoc]
  rw [add_mulVec, mulVec_add, mulVec_smul, mulVec_coef hS, mulVec_inv_mulVec (one_add_posDef hS) o.dir, smul_mulVec,
    mulVec_add, mulVec_smul, vecMulVec_mulVec, vecMulVec_mulVec, add_assoc]
  congr 1
  ext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  change _ + o.weight * (o.dir i * (o.dir ⬝ᵥ m.coef) + _ * (o.dir i * m.share o.dir)) = _
  field_simp
  ring

/-- After one hour, the forecast for the same inputs is a mixture of the old forecast and of what was observed: it moves
towards the observation and does not pass it.
Does not say: what happens to the forecast for other inputs, which moves too (`coef_learn`). -/
theorem forecast_learn {m : Memory p} (hS : m.S.PosSemidef) {o : Obs p} (ho : 0 ≤ o.weight) (f : ℝ) :
    ∃ g ∈ Set.Ico (0 : ℝ) 1,
      (m.learn o).forecast f o.dir = (1 - g) * m.forecast f o.dir + g * (f + o.resid) := by
  have hs := mul_nonneg ho (share_nonneg hS o.dir)
  have hpos : 0 < 1 + o.weight * m.share o.dir := by linarith
  refine ⟨o.weight * m.share o.dir / (1 + o.weight * m.share o.dir), ⟨div_nonneg hs hpos.le, ?_⟩, ?_⟩
  · rw [div_lt_one hpos]
    linarith
  · rw [forecast, forecast, coef_learn hS ho, dotProduct_add, dotProduct_smul, smul_eq_mul, ← share]
    field_simp
    ring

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

/-- A station with history never states more uncertainty than a new one in the same weather.
Does not say: that its forecasts are more accurate than those of a new station. -/
theorem share_le_new_station {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) :
    m.share φ ≤ (empty : Memory p).share φ := by
  simpa [share, empty] using share_add_le PosSemidef.zero hS φ

/-- **One more hour never raises the stated uncertainty** about the station, in any direction `φ`.
Does not say: that more data never hurts the forecast, because a wrong reading does (`Limits.more_data_can_hurt`); nor
that the uncertainty never rises from one day to the next, because forgetting raises it (`share_le_fade`). -/
theorem share_learn_le {m : Memory p} (hS : m.S.PosSemidef) {o : Obs p} (ho : 0 ≤ o.weight) (φ : Fin p → ℝ) :
    (m.learn o).share φ ≤ m.share φ := by
  exact share_add_le hS ((posSemidef_vecMulVec_self_star o.dir).smul ho) φ

/-- Forgetting never lowers the stated uncertainty about the station.
Does not say: that forgetting makes the forecasts worse. At a station that changes it can help; that is measured. -/
theorem share_le_fade {γ : ℝ} (hγ : 0 ≤ γ) (hγ1 : γ ≤ 1) {m : Memory p} (hS : m.S.PosSemidef) (φ : Fin p → ℝ) :
    m.share φ ≤ (m.fade γ).share φ := by
  have h := share_add_le (hS.smul hγ) (hS.smul (sub_nonneg.2 hγ1)) φ
  rwa [← add_smul, add_sub_cancel, one_smul] at h

/-- Forecast for day `D` when the last day already known is `D - delay`: the memory holds days `0 .. D - delay`, or
nothing while `D < delay`. The program uses delays 2, 3 and 4 for forecasts one, two and three days ahead. -/
noncomputable def issueAt (delay : ℕ) (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) : ℝ :=
  (run γ (days.take (D + 1 - delay))).forecast f φ

/-- **No look-ahead in the memory, at any delay**: two histories that agree up to day `D - delay` give the same forecast
for day `D`, whatever happens later. True almost by construction.
Does not say: that the whole forecast is free of look-ahead. `f` and `φ` are given here; in the program they come from a
trained network whose inputs include past errors, and that part is checked by tests. -/
theorem causalAt (delay : ℕ) (γ : ℝ) {days days' : List (List (Obs p))} {D : ℕ}
    (h : ∀ i, i + delay ≤ D → days[i]? = days'[i]?) (f : ℝ) (φ : Fin p → ℝ) :
    issueAt delay γ days D f φ = issueAt delay γ days' D f φ := by
  have htake : days.take (D + 1 - delay) = days'.take (D + 1 - delay) := by
    refine List.ext_getElem? fun i => ?_
    rw [List.getElem?_take, List.getElem?_take]
    split_ifs with hi
    · exact h i (by omega)
    · rfl
  rw [issueAt, issueAt, htake]

/-- Forecast issued for day `D`. The memory holds days `0 .. D-2`: later days are not known at issue time. -/
noncomputable def issue (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) : ℝ :=
  (run γ (days.take (D - 1))).forecast f φ

/-- `issue` is the forecast one day ahead: the case of a two-day delay. -/
theorem issue_eq_issueAt (γ : ℝ) (days : List (List (Obs p))) (D : ℕ) (f : ℝ) (φ : Fin p → ℝ) :
    issue γ days D f φ = issueAt 2 γ days D f φ := by
  rw [issue, issueAt, show D + 1 - 2 = D - 1 by omega]

/-- `causalAt` one day ahead: two histories that agree up to day `D-2` give the same forecast for day `D`,
whatever happens from day `D-1` on. -/
theorem causal (γ : ℝ) {days days' : List (List (Obs p))} {D : ℕ}
    (h : ∀ i < D - 1, days[i]? = days'[i]?) (f : ℝ) (φ : Fin p → ℝ) :
    issue γ days D f φ = issue γ days' D f φ := by
  rw [issue_eq_issueAt, issue_eq_issueAt]
  exact causalAt 2 γ (fun i hi => h i (by omega)) f φ

/-- A city without any history gets exactly the baseline of the master, at any delay. True by construction.
Does not say: that this baseline is good. -/
theorem new_city_gets_masterAt (delay : ℕ) (γ f : ℝ) (φ : Fin p → ℝ) (D : ℕ) : issueAt delay γ [] D f φ = f := by
  simp [issueAt, run, forecast, coef, empty]

/-- The same for `issue`, one day ahead. -/
theorem new_city_gets_master (γ f : ℝ) (φ : Fin p → ℝ) (D : ℕ) : issue γ [] D f φ = f := by
  rw [issue_eq_issueAt, new_city_gets_masterAt]

/-- The uncertainty stated for a new city is not that of the baseline alone: `φ ⬝ᵥ φ` is added to the noise.
Does not say: that this is the right amount. -/
theorem share_new_city (φ : Fin p → ℝ) : (empty : Memory p).share φ = φ ⬝ᵥ φ := by
  simp [share, empty]

/-- Without directions the recipe is the baseline alone. True by construction.
Does not say: that the model is at least as good as a global network trained on its own. -/
theorem global_model_is_special_case (m : Memory 0) (f : ℝ) (φ : Fin 0 → ℝ) : m.forecast f φ = f := by
  simp [forecast, dotProduct]

/-- The state after one more day depends only on the stored state and on that day. True by construction. -/
theorem run_append (γ : ℝ) (days : List (List (Obs p))) (today : List (Obs p)) :
    run γ (days ++ [today]) = (run γ days).day γ today := by
  simp [run]

end MasterApprentice
