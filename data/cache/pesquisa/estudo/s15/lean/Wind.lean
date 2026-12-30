import Mathlib.Analysis.Complex.Isometry
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Formal.Apprentice

/-!
# Wind as one complex number

A wind is one complex number `V = u + i v` (east + i north). Multiplying it by a number `t` with `‖t‖ = 1` turns it.

The model rests on four principles. They are assumed here, not proved; only data can support them:
* A1 the part of the correction shared by all places does not know where north is;
* A2 seen in a mirror, the northern hemisphere behaves like the southern one;
* A3 a place answers the flow by a real-linear map plus a drift;
* A4 the answer depends on the weather only through numbers that do not change when the frame is turned (nor, for A2,
  when it is seen in a mirror).

Part 1 proves which formulas the principles leave (1 to 4). Part 2 proves that the memory of a place, which is the
existing real-valued memory of `Formal.Apprentice` fed with two real rows per hour, respects them (5 to 7). Part 3 puts
both together. Statements marked "a caution" show where a tempting reading of 1 to 7 is false.
Nothing here says that the real atmosphere obeys A1-A4 or that a forecast will be right.
-/

set_option autoImplicit false
set_option relaxedAutoImplicit false

open Complex ComplexConjugate

namespace Wind

/-! ## Part 1: what the principles leave -/

section Principles

variable {X : Type*}

/-- **1.** Every real-linear map of the plane is `z ↦ a z + b conj z`, for exactly one pair `(a, b)`. -/
theorem real_linear_form (L : ℂ →ₗ[ℝ] ℂ) : ∃! c : ℂ × ℂ, ∀ z, L z = c.1 * z + c.2 * conj z := by
  have h (z : ℂ) : L z = z.re * L 1 + z.im * L I := by
    conv_lhs => rw [show z = z.re • (1 : ℂ) + z.im • I by simp]
    rw [map_add, map_smul, map_smul, real_smul, real_smul]
  refine ⟨((L 1 - I * L I) / 2, (L 1 + I * L I) / 2), fun z => ?_, fun c hc => ?_⟩
  · rw [h z]
    apply Complex.ext <;> simp <;> ring
  · have h1 := hc 1
    have hI := hc I
    simp only [map_one, mul_one, conj_I, mul_neg] at h1 hI
    refine Prod.ext ?_ ?_ <;> simp only [h1, hI]
    · linear_combination ((c.1 - c.2) / 2) * I_sq
    · linear_combination (-(c.1 - c.2) / 2) * I_sq

/-- **1, what the two numbers do.** `1 + a` multiplies the speed by `‖1 + a‖` and turns the wind by `arg (1 + a)`; `b`
adds `‖b‖` times the wind when it blows along the axis of angle `arg b / 2`, and takes as much away when it blows
across. -/
theorem exposure_turning_channelling (a b z : ℂ) (x : ℝ) :
    (1 + a) * z = ‖1 + a‖ * exp (arg (1 + a) * I) * z ∧
    b * conj (x * exp (arg b / 2 * I)) = ‖b‖ * (x * exp (arg b / 2 * I)) ∧
    b * conj (x * (I * exp (arg b / 2 * I))) = -(‖b‖ * (x * (I * exp (arg b / 2 * I)))) := by
  have key : b * conj (exp (arg b / 2 * I)) = ‖b‖ * exp (arg b / 2 * I) := by
    nth_rewrite 1 [← norm_mul_exp_arg_mul_I b]
    rw [← exp_conj, mul_assoc, ← exp_add]
    congr 2
    simp only [map_mul, map_div₀, conj_ofReal, conj_I, map_ofNat]
    ring
  refine ⟨by rw [norm_mul_exp_arg_mul_I], ?_, ?_⟩
  · rw [map_mul, conj_ofReal]
    linear_combination (x : ℂ) * key
  · rw [map_mul, map_mul, conj_ofReal, conj_I]
    linear_combination (-(x : ℂ) * I) * key

/-- **2, channelling.** A linear answer ignores a quarter turn of the frame exactly when its channelling part `b` is
zero. -/
theorem no_channelling (a b : ℂ) :
    (∀ z, a * (I * z) + b * conj (I * z) = I * (a * z + b * conj z)) ↔ b = 0 := by
  refine ⟨fun h => ?_, fun h z => by rw [h]; ring⟩
  have h1 := h 1
  simp only [map_one, conj_I, mul_one] at h1
  exact (mul_eq_zero.1 (show b * I = 0 by linear_combination (-1 / 2 : ℂ) * h1)).resolve_right I_ne_zero

/-- **2.** For a real-linear map it is the same to ignore a quarter turn, to ignore every turn, and to be `z ↦ a z`:
exposure and turning are all that is left. -/
theorem frame_indifferent_form (L : ℂ →ₗ[ℝ] ℂ) :
    [∀ z, L (I * z) = I * L z,
     ∀ t : ℂ, ‖t‖ = 1 → ∀ z, L (t * z) = t * L z,
     ∃ a : ℂ, ∀ z, L z = a * z].TFAE := by
  tfae_have 1 → 3 := fun h => by
    obtain ⟨c, hc, -⟩ := real_linear_form L
    have hb := (no_channelling c.1 c.2).1 fun z => by rw [← hc, ← hc, h]
    exact ⟨c.1, fun z => by rw [hc, hb, zero_mul, add_zero]⟩
  tfae_have 3 → 2 := fun ⟨a, ha⟩ t _ z => by rw [ha, ha, mul_left_comm]
  tfae_have 2 → 1 := fun h => h I norm_I
  tfae_finish

/-- **3.** If the map must also look the same in a mirror, the number `a` is real: it can change the speed of the wind
but not turn it aside. -/
theorem mirror_removes_turning (L : ℂ →ₗ[ℝ] ℂ) :
    ((∀ z, L (I * z) = I * L z) ∧ ∀ z, L (conj z) = conj (L z)) ↔ ∃ r : ℝ, ∀ z, L z = r * z := by
  constructor
  · rintro ⟨hturn, hmirror⟩
    obtain ⟨a, ha⟩ := ((frame_indifferent_form L).out 1 3).1 hturn
    obtain ⟨r, hr⟩ := conj_eq_iff_real.1 (show conj a = a by simpa [ha] using (hmirror 1).symm)
    exact ⟨r, fun z => by rw [ha, hr]⟩
  · rintro ⟨r, hr⟩
    exact ⟨fun z => by rw [hr, hr, mul_left_comm], fun z => by simp [hr]⟩

/-- **3, for any rule.** Linear or not, a rule that ignores the frame and looks the same in a mirror returns a real
multiple of the wind: without the sign of the hemisphere the shared correction could not turn the wind. -/
theorem no_hemisphere_no_turning (F : ℂ → X → ℂ) (hturn : ∀ t V s, ‖t‖ = 1 → V ≠ 0 → F (t * V) s = t * F V s)
    (hmirror : ∀ V s, V ≠ 0 → F (conj V) s = conj (F V s)) {V : ℂ} (hV : V ≠ 0) (s : X) :
    ∃ r : ℝ, F V s = r * V := by
  have hr : (‖V‖ : ℂ) ≠ 0 := by simpa
  obtain ⟨r, h⟩ := conj_eq_iff_real.1 (show conj (F ‖V‖ s) = F ‖V‖ s by simpa using (hmirror ‖V‖ s hr).symm)
  have hV' := hturn (V / ‖V‖) ‖V‖ s (by simp [hV]) hr
  rw [div_mul_cancel₀ _ hr, h] at hV'
  exact ⟨r / ‖V‖, by rw [hV']; push_cast; ring⟩

/-- **4.** A rule `F`, linear or not, that turns with the frame is the direction of the wind times a complex number
that depends only on the speed and on the scalars `s`; and every such formula turns with the frame. -/
theorem equivariant_vector_form (F : ℂ → X → ℂ) :
    (∀ t V s, ‖t‖ = 1 → V ≠ 0 → F (t * V) s = t * F V s) ↔
      ∃ g : ℝ → X → ℂ, ∀ V s, V ≠ 0 → F V s = V / ‖V‖ * g ‖V‖ s := by
  constructor
  · intro h
    refine ⟨fun r s => F r s, fun V s hV => ?_⟩
    have hr : (‖V‖ : ℂ) ≠ 0 := by simpa
    rw [← h _ _ s (by simp [hV]) hr, div_mul_cancel₀ _ hr]
  · rintro ⟨g, hg⟩ t V s ht hV
    have h0 : t ≠ 0 := by rintro rfl; simp at ht
    rw [hg _ s (mul_ne_zero h0 hV), hg V s hV, norm_mul, ht, one_mul, mul_div_assoc, mul_assoc]

/-- **4, calm.** In a calm there is no direction, so a rule that turns with the frame must return zero there. -/
theorem no_shared_correction_in_calm (F : ℂ → X → ℂ) (s : X) (h : ∀ t : ℂ, ‖t‖ = 1 → F (t * 0) s = t * F 0 s) :
    F 0 s = 0 := by
  have h1 := h (-1) (by simp)
  rw [mul_zero, neg_one_mul] at h1
  exact self_eq_neg.1 h1

/-- **4, with the mirror.** Turning with the frame and swapping hemispheres in the mirror hold together exactly when the
rule is `n (f₁ + i h f₂)`, with real `f₁, f₂` that do not depend on the hemisphere `h = ±1`: the turning part is odd in
`h`. -/
theorem shared_correction_form (F : ℤˣ → ℂ → X → ℂ) :
    ((∀ h t V s, ‖t‖ = 1 → V ≠ 0 → F h (t * V) s = t * F h V s) ∧
      ∀ h V s, V ≠ 0 → F (-h) (conj V) s = conj (F h V s)) ↔
    ∃ f₁ f₂ : ℝ → X → ℝ, ∀ h V s, V ≠ 0 →
      F h V s = V / ‖V‖ * (f₁ ‖V‖ s + I * (h : ℤ) * f₂ ‖V‖ s) := by
  constructor
  · rintro ⟨hturn, hmirror⟩
    refine ⟨fun r s => (F 1 r s).re, fun r s => (F 1 r s).im, fun h V s hV => ?_⟩
    have hr : (‖V‖ : ℂ) ≠ 0 := by simpa
    have hm := hmirror 1 ‖V‖ s hr
    have hV' := hturn h _ _ s (by simp [hV] : ‖V / ‖V‖‖ = 1) hr
    rw [conj_ofReal] at hm
    rw [div_mul_cancel₀ _ hr] at hV'
    rw [hV']
    congr 1
    obtain rfl | rfl := Int.units_eq_one_or h
    · apply Complex.ext <;> simp
    · rw [hm]
      apply Complex.ext <;> simp
  · rintro ⟨f₁, f₂, hF⟩
    refine ⟨fun h => (equivariant_vector_form (F h)).2 ⟨fun r s => f₁ r s + I * (h : ℤ) * f₂ r s, hF h⟩,
      fun h V s hV => ?_⟩
    rw [hF _ _ s (by simpa using hV), hF _ V s hV]
    simp

/-- **A caution for A2.** If the rule may use the latitude, whose sign the mirror changes, then on the equator the
shared correction cannot turn the wind; the sign `h = ±1` lets the turning jump there instead. -/
theorem no_turning_on_the_equator (F : ℝ → ℂ → X → ℂ)
    (hturn : ∀ lat t V s, ‖t‖ = 1 → V ≠ 0 → F lat (t * V) s = t * F lat V s)
    (hmirror : ∀ lat V s, V ≠ 0 → F (-lat) (conj V) s = conj (F lat V s)) {V : ℂ} (hV : V ≠ 0) (s : X) :
    ∃ r : ℝ, F 0 V s = r * V :=
  no_hemisphere_no_turning (F 0) (hturn 0) (fun V s hV => by simpa using hmirror 0 V s hV) hV s

/-- **4, what A4 leaves out.** If the rule also sees other winds `D k` (deviations of the models, recent errors), A1
alone allows any function of the speed, the scalars and those winds measured along and across the forecast wind. -/
theorem many_vectors_form {ι : Type*} (F : ℂ → (ι → ℂ) → X → ℂ) :
    (∀ t V D s, ‖t‖ = 1 → V ≠ 0 → F (t * V) (fun k => t * D k) s = t * F V D s) ↔
      ∃ g : ℝ → (ι → ℂ) → X → ℂ, ∀ V D s, V ≠ 0 →
        F V D s = V / ‖V‖ * g ‖V‖ (fun k => conj (V / ‖V‖) * D k) s := by
  constructor
  · intro h
    refine ⟨fun r D s => F r D s, fun V D s hV => ?_⟩
    have hr : (‖V‖ : ℂ) ≠ 0 := by simpa
    have hn : V / ‖V‖ * conj (V / ‖V‖) = 1 := by rw [mul_conj']; simp [hV]
    rw [← h _ _ _ s (by simp [hV]) hr, div_mul_cancel₀ _ hr]
    simp only [← mul_assoc, hn, one_mul]
  · rintro ⟨g, hg⟩ t V D s ht hV
    have h0 : t ≠ 0 := by rintro rfl; simp at ht
    have ht' : conj t * t = 1 := by rw [conj_mul', ht]; simp
    rw [hg _ _ s (mul_ne_zero h0 hV), hg V D s hV, norm_mul, ht, one_mul, mul_div_assoc, mul_assoc]
    congr 3
    funext k
    rw [map_mul]
    linear_combination (conj (V / ‖V‖) * D k) * ht'

end Principles

/-! ## Part 2: the memory of a place -/

section Place

open MasterApprentice
open scoped Matrix

variable {p q : ℕ}

/-- One past hour as the memory sees it: one complex feature per complex coefficient, the weight (never negative; for
example one over the noise variance of each component) and the residual wind (observed minus shared forecast). -/
structure Lesson (p : ℕ) where
  feature : Fin p → ℂ
  weight : ℝ
  weight_nonneg : 0 ≤ weight
  resid : ℂ

/-- The row of the east component, `[Fr, -Fi]`, for the unknowns `(real parts, imaginary parts)`. -/
def eastRow (F : Fin p → ℂ) : Fin (p + p) → ℝ := Fin.append (fun k => (F k).re) fun k => -(F k).im

/-- The row of the north component, `[Fi, Fr]`. -/
def northRow (F : Fin p → ℂ) : Fin (p + p) → ℝ := Fin.append (fun k => (F k).im) fun k => (F k).re

/-- Complex coefficients written as the list of their real parts, then of their imaginary parts. -/
def flat (θ : Fin p → ℂ) : Fin (p + p) → ℝ := Fin.append (fun k => (θ k).re) fun k => (θ k).im

/-- The same list read back as complex coefficients. -/
def unflat (d : Fin (p + p) → ℝ) (k : Fin p) : ℂ := ⟨d (Fin.castAdd p k), d (Fin.natAdd p k)⟩

/-- One hour gives the existing memory two real rows with the same weight. -/
def Lesson.rows (o : Lesson p) : List (Obs (p + p)) :=
  [⟨eastRow o.feature, o.weight, o.resid.re⟩, ⟨northRow o.feature, o.weight, o.resid.im⟩]

/-- The memory of a place: the existing real-valued memory fed with those rows, day by day, with forgetting `γ`. -/
def memory (γ : ℝ) (days : List (List (Lesson p))) : Memory (p + p) := Memory.run γ (days.map (·.flatMap Lesson.rows))

/-- The complex coefficients that the memory has learned. -/
noncomputable def coef (γ : ℝ) (days : List (List (Lesson p))) : Fin p → ℂ := unflat (memory γ days).coef

/-- What the place adds to the shared forecast of an hour with features `F`. -/
noncomputable def correction (γ : ℝ) (days : List (List (Lesson p))) (F : Fin p → ℂ) : ℂ := ∑ k, F k * coef γ days k

/-- A sum over days in which a day of age `a` counts `γ ^ a`. -/
def agedSum {α : Type*} (γ : ℝ) (days : List α) (c : α → ℝ) : ℝ :=
  ∑ i : Fin days.length, γ ^ (days.length - 1 - (i : ℕ)) * c (days.get i)

/-- Weighted squared error of the coefficients `θ` on the past. -/
noncomputable def pastError (γ : ℝ) (days : List (List (Lesson p))) (θ : Fin p → ℂ) : ℝ :=
  agedSum γ days fun day => (day.map fun o => o.weight * ‖o.resid - ∑ k, o.feature k * θ k‖ ^ 2).sum

/-- The ridge objective: past error plus the squared size of the coefficients (the isotropic Gaussian prior). -/
noncomputable def objective (γ : ℝ) (days : List (List (Lesson p))) (θ : Fin p → ℂ) : ℝ :=
  ∑ k, ‖θ k‖ ^ 2 + pastError γ days θ

/-- Auxiliary: changing every day first and summing afterwards. -/
lemma agedSum_map {α β : Type*} (γ : ℝ) (days : List α) (f : α → β) (c : β → ℝ) :
    agedSum γ (days.map f) c = agedSum γ days fun x => c (f x) :=
  Fintype.sum_equiv (finCongr (List.length_map f)) _ _ fun i => by simp

/-- Auxiliary: a sum over the rows of all hours is a sum over the hours. -/
lemma sum_flatMap {α β M : Type*} [AddCommMonoid M] (f : α → List β) (c : β → M) (l : List α) :
    ((l.flatMap f).map c).sum = (l.map fun a => ((f a).map c).sum).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

/-- Auxiliary: writing and reading back changes nothing. -/
lemma flat_unflat (d : Fin (p + p) → ℝ) : flat (unflat d) = d := Fin.append_castAdd_natAdd (f := d)

/-- Auxiliary: reading and writing back changes nothing. -/
lemma unflat_flat (θ : Fin p → ℂ) : unflat (flat θ) = θ := by
  funext k
  simp only [unflat, flat, Fin.append_left, Fin.append_right, Complex.eta]

/-- Auxiliary: the east row gives the east component of the complex sum. -/
lemma eastRow_dot (F θ : Fin p → ℂ) : eastRow F ⬝ᵥ flat θ = (∑ k, F k * θ k).re := by
  simp only [eastRow, flat, dotProduct, Fin.sum_univ_add, Fin.append_left, Fin.append_right, re_sum, mul_re, neg_mul,
    Finset.sum_neg_distrib, Finset.sum_sub_distrib]
  ring

/-- Auxiliary: the north row gives the north component of the complex sum. -/
lemma northRow_dot (F θ : Fin p → ℂ) : northRow F ⬝ᵥ flat θ = (∑ k, F k * θ k).im := by
  simp only [northRow, flat, dotProduct, Fin.sum_univ_add, Fin.append_left, Fin.append_right, im_sum, mul_im,
    Finset.sum_add_distrib, add_comm]

/-- Auxiliary: writing coefficients as real numbers keeps their size. -/
lemma flat_dot_self (θ : Fin p → ℂ) : flat θ ⬝ᵥ flat θ = ∑ k, ‖θ k‖ ^ 2 := by
  simp only [flat, dotProduct, Fin.sum_univ_add, Fin.append_left, Fin.append_right, ← Finset.sum_add_distrib,
    Complex.sq_norm, normSq_apply]

/-- **5, the existing memory applies unchanged.** What it minimises on the two real rows is the complex ridge objective,
and its two real forecasts are the east and north components of the corrected wind. -/
theorem real_rows_same_problem (γ : ℝ) (days : List (List (Lesson p))) :
    (∀ θ, loss γ (days.map (·.flatMap Lesson.rows)) (flat θ) = objective γ days θ) ∧
    ∀ f F, (f + correction γ days F).re = (memory γ days).forecast f.re (eastRow F) ∧
      (f + correction γ days F).im = (memory γ days).forecast f.im (northRow F) := by
  refine ⟨fun θ => ?_, fun f F => ?_⟩
  · change _ + agedSum γ (days.map (·.flatMap Lesson.rows))
      (fun day => (day.map fun o => o.weight * (o.resid - o.dir ⬝ᵥ flat θ) ^ 2).sum) = _
    rw [agedSum_map, flat_dot_self, objective, pastError]
    congr 2
    funext day
    rw [sum_flatMap]
    refine congrArg List.sum (List.map_congr_left fun o _ => ?_)
    simp only [Lesson.rows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, eastRow_dot, northRow_dot,
      Complex.sq_norm, normSq_apply, sub_re, sub_im]
    ring
  · rw [Memory.forecast, Memory.forecast, ← flat_unflat (memory γ days).coef, eastRow_dot, northRow_dot]
    exact ⟨rfl, rfl⟩

/-- Auxiliary: no row has a negative weight. -/
lemma nonneg_rows (days : List (List (Lesson p))) : NonnegWeights (days.map (·.flatMap Lesson.rows)) := by
  simp only [NonnegWeights, List.mem_map]
  rintro _ ⟨day, -, rfl⟩ x hx
  obtain ⟨o, -, hx⟩ := List.mem_flatMap.1 hx
  simp only [Lesson.rows, List.mem_cons, List.not_mem_nil, or_false] at hx
  obtain rfl | rfl := hx <;> exact o.weight_nonneg

/-- **5, the ridge solution.** The learned coefficients are the only best fit of the ridge objective: any others are
strictly worse. -/
theorem coef_is_the_only_best_fit {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson p))) {θ : Fin p → ℂ}
    (hθ : θ ≠ coef γ days) : objective γ days (coef γ days) < objective γ days θ := by
  rw [← (real_rows_same_problem γ days).1, ← (real_rows_same_problem γ days).1, coef, flat_unflat]
  exact coef_unique_minimiser hγ (nonneg_rows days) fun h => hθ (by rw [← unflat_flat θ, h]; rfl)

/-- Auxiliary: no coefficients do better than the learned ones. -/
lemma objective_coef_le {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson p))) (θ : Fin p → ℂ) :
    objective γ days (coef γ days) ≤ objective γ days θ := by
  obtain rfl | h := eq_or_ne θ (coef γ days)
  exacts [le_rfl, (coef_is_the_only_best_fit hγ days h).le]

/-- Auxiliary: if renaming the coefficients by `T` turns one problem into another, it turns its solution into the
solution of the other. -/
lemma coef_of_same_problem {γ : ℝ} (hγ : 0 ≤ γ) {days days' : List (List (Lesson p))} {T : (Fin p → ℂ) → Fin p → ℂ}
    (hT : Function.Surjective T) (h : ∀ θ, objective γ days' (T θ) = objective γ days θ) :
    coef γ days' = T (coef γ days) := by
  obtain ⟨θ, hθ⟩ := hT (coef γ days')
  by_contra hne
  have h₁ := coef_is_the_only_best_fit hγ days' (Ne.symm hne)
  rw [h, ← hθ, h] at h₁
  exact h₁.not_ge (objective_coef_le hγ days θ)

/-- Auxiliary: changing every past hour without changing its error does not change the past error. -/
lemma pastError_map (γ : ℝ) (days : List (List (Lesson p))) (f : Lesson p → Lesson q) {θ : Fin p → ℂ}
    {θ' : Fin q → ℂ} (hf : ∀ o, (f o).weight * ‖(f o).resid - ∑ k, (f o).feature k * θ' k‖ ^ 2 =
      o.weight * ‖o.resid - ∑ k, o.feature k * θ k‖ ^ 2) :
    pastError γ (days.map (·.map f)) θ' = pastError γ days θ := by
  rw [pastError, agedSum_map, pastError]
  simp only [List.map_map, Function.comp_def, hf]

/-- The three kinds of coefficient: `a` multiplies the direction `n` of the forecast wind, `b` multiplies `conj n`,
and `c` multiplies no direction. -/
inductive Part | flow | axis | drift

namespace Part

/-- The direction that a coefficient multiplies. -/
def along : Part → ℂ → ℂ
  | flow, n => n
  | axis, n => conj n
  | drift, _ => 1

/-- The factor that a feature gets when the frame is turned by `t`. -/
def turnFeature : Part → ℂ → ℂ
  | flow, t => t
  | axis, t => conj t
  | drift, _ => 1

/-- The factor that a coefficient gets when the frame is turned by `t`: none for `a`, twice the angle for `b`, once the
angle for `c`. -/
def turnCoef : Part → ℂ → ℂ
  | flow, _ => 1
  | axis, t => t ^ 2
  | drift, t => t

/-- Auxiliary: turning does not change the size of a coefficient. -/
lemma norm_turnCoef (k : Part) {t : ℂ} (ht : ‖t‖ = 1) : ‖k.turnCoef t‖ = 1 := by cases k <;> simp [turnCoef, ht]

/-- Auxiliary: turning does not change the size of a feature. -/
lemma norm_turnFeature (k : Part) {t : ℂ} (ht : ‖t‖ = 1) : ‖k.turnFeature t‖ = 1 := by
  cases k <;> simp [turnFeature, ht]

/-- Auxiliary: feature and coefficient together turn exactly once. -/
lemma turnFeature_mul_turnCoef (k : Part) {t : ℂ} (ht : ‖t‖ = 1) : k.turnFeature t * k.turnCoef t = t := by
  have h : conj t * t = 1 := by rw [conj_mul', ht]; simp
  cases k <;> simp only [turnFeature, turnCoef]
  · ring
  · linear_combination t * h
  · ring

end Part

/-- **From A3 to the model.** A real-linear answer plus a drift is one coefficient of each kind, with the features
`speed · n`, `speed · conj n` and `1`. -/
theorem linear_answer_has_three_parts (L : ℂ →ₗ[ℝ] ℂ) (c : ℂ) : ∃ a b : ℂ, ∀ V : ℂ,
    L V + c = ‖V‖ * Part.flow.along (V / ‖V‖) * a + ‖V‖ * Part.axis.along (V / ‖V‖) * b +
      Part.drift.along (V / ‖V‖) * c := by
  obtain ⟨d, hd, -⟩ := real_linear_form L
  refine ⟨d.1, d.2, fun V => ?_⟩
  have h : (‖V‖ : ℂ) * (V / ‖V‖) = V := mul_div_cancel_of_imp' fun h => by simpa using h
  have h' : (‖V‖ : ℂ) * conj (V / ‖V‖) = conj V := by
    calc (‖V‖ : ℂ) * conj (V / ‖V‖) = conj (‖V‖ * (V / ‖V‖)) := by rw [map_mul, conj_ofReal]
      _ = conj V := by rw [h]
  simp only [Part.along, h, h', hd]
  ring

/-- The same past hour in a frame turned by `t`. -/
def Lesson.turn (part : Fin p → Part) (t : ℂ) (o : Lesson p) : Lesson p :=
  ⟨fun k => (part k).turnFeature t * o.feature k, o.weight, o.weight_nonneg, t * o.resid⟩

/-- The same past hour seen in a mirror. -/
def Lesson.mirror (o : Lesson p) : Lesson p :=
  ⟨fun k => conj (o.feature k), o.weight, o.weight_nonneg, conj o.resid⟩

/-- **5.** Turn every past and present wind by one angle: the coefficients `a` do not change, `b` turns by twice the
angle, `c` by the angle, and the correction of the place turns by the angle. -/
theorem memory_turns_with_the_frame {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson p))) (part : Fin p → Part) {t : ℂ}
    (ht : ‖t‖ = 1) :
    (∀ k, coef γ (days.map (·.map (Lesson.turn part t))) k = (part k).turnCoef t * coef γ days k) ∧
      ∀ F, correction γ (days.map (·.map (Lesson.turn part t))) (fun k => (part k).turnFeature t * F k) =
        t * correction γ days F := by
  have hsum (F θ : Fin p → ℂ) :
      ∑ k, (part k).turnFeature t * F k * ((part k).turnCoef t * θ k) = t * ∑ k, F k * θ k := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by
      linear_combination (F k * θ k) * (part k).turnFeature_mul_turnCoef ht
  have hcoef : coef γ (days.map (·.map (Lesson.turn part t))) = fun k => (part k).turnCoef t * coef γ days k := by
    refine coef_of_same_problem hγ (T := fun θ k => (part k).turnCoef t * θ k)
      (fun θ => ⟨fun k => ((part k).turnCoef t)⁻¹ * θ k, funext fun k => ?_⟩) fun θ => ?_
    · exact mul_inv_cancel_left₀ (norm_ne_zero_iff.1 (by simp [(part k).norm_turnCoef ht])) _
    · rw [objective, objective, pastError_map γ days (Lesson.turn part t) (θ := θ) fun o => ?_]
      · simp only [norm_mul, (part _).norm_turnCoef ht, one_mul]
      · simp only [Lesson.turn, hsum, ← mul_sub, norm_mul, ht, one_mul]
  exact ⟨congrFun hcoef, fun F => by rw [correction, hcoef]; exact hsum F _⟩

/-- **5, the mirror.** In a mirror, every coefficient and the correction of the place become their mirror images. -/
theorem memory_in_the_mirror {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson p))) :
    (∀ k, coef γ (days.map (·.map Lesson.mirror)) k = conj (coef γ days k)) ∧
      ∀ F, correction γ (days.map (·.map Lesson.mirror)) (fun k => conj (F k)) = conj (correction γ days F) := by
  have hsum (F θ : Fin p → ℂ) : ∑ k, conj (F k) * conj (θ k) = conj (∑ k, F k * θ k) := by
    simp only [map_sum, map_mul]
  have hcoef : coef γ (days.map (·.map Lesson.mirror)) = fun k => conj (coef γ days k) := by
    refine coef_of_same_problem hγ (T := fun θ k => conj (θ k)) (fun θ => ⟨fun k => conj (θ k), by simp⟩) fun θ => ?_
    rw [objective, objective, pastError_map γ days Lesson.mirror (θ := θ) fun o => ?_]
    · simp only [norm_conj]
    · simp only [Lesson.mirror, hsum, ← map_sub, norm_conj]
  exact ⟨congrFun hcoef, fun F => by rw [correction, hcoef]; exact hsum F _⟩

open ProbabilityTheory in
/-- **5, the prior.** The isotropic Gaussian from which the coefficients of a place are drawn is the same law before and
after the coefficients are turned as in 5. -/
theorem prior_turns_into_itself (part : Fin p → Part) {t : ℂ} (ht : ‖t‖ = 1) :
    (stdGaussian (EuclideanSpace ℂ (Fin p))).map (fun θ => WithLp.toLp 2 fun k => (part k).turnCoef t * θ k) =
      stdGaussian (EuclideanSpace ℂ (Fin p)) := by
  let e (k : Fin p) : ℂ ≃ₗᵢ[ℝ] ℂ :=
    rotation ⟨(part k).turnCoef t, by simpa [Submonoid.unitSphere] using (part k).norm_turnCoef ht⟩
  exact stdGaussian_map (LinearIsometryEquiv.piLpCongrRight 2 e)

/-- Auxiliary: the quadratic form solved by the memory is the size of `θ` plus the weighted squared size of what `θ`
would have added to the past forecasts. -/
lemma quadratic_form (γ : ℝ) (days : List (List (Lesson p))) (θ : Fin p → ℂ) :
    flat θ ⬝ᵥ (1 + (memory γ days).S) *ᵥ flat θ =
      ∑ k, ‖θ k‖ ^ 2 + agedSum γ days fun day => (day.map fun o => o.weight * ‖∑ k, o.feature k * θ k‖ ^ 2).sum := by
  rw [Matrix.add_mulVec, Matrix.one_mulVec, dotProduct_add, flat_dot_self, memory, (run_eq_batch γ _).1]
  simp only [Matrix.sum_mulVec, Matrix.smul_mulVec, dotProduct_sum, dotProduct_smul, smul_eq_mul]
  change _ + agedSum γ (days.map (·.flatMap Lesson.rows)) (fun day => flat θ ⬝ᵥ gram day *ᵥ flat θ) = _
  rw [agedSum_map]
  congr 2
  funext day
  induction day with
  | nil => simp [gram]
  | cons o day ih =>
    have h : gram ((o :: day).flatMap Lesson.rows) =
        o.weight • Matrix.vecMulVec (eastRow o.feature) (eastRow o.feature) +
          (o.weight • Matrix.vecMulVec (northRow o.feature) (northRow o.feature) + gram (day.flatMap Lesson.rows)) := by
      simp [gram, Lesson.rows]
    simp only [h, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.vecMulVec_mulVec, op_smul_eq_smul, dotProduct_add,
      dotProduct_smul, smul_eq_mul, dotProduct_comm (flat θ) (eastRow _), dotProduct_comm (flat θ) (northRow _),
      eastRow_dot, northRow_dot, ih, List.map_cons, List.sum_cons, Complex.sq_norm, normSq_apply]
    ring

/-- Auxiliary: the stated variance of `φ` is the largest value of `2 φ·d - d·(1 + S) d`. -/
lemma le_share {r : ℕ} {m : Memory r} (hm : (1 + m.S).PosDef) (φ d : Fin r → ℝ) :
    2 * (φ ⬝ᵥ d) - d ⬝ᵥ (1 + m.S) *ᵥ d ≤ m.share φ := by
  have h := hm.posSemidef.dotProduct_mulVec_nonneg ((1 + m.S)⁻¹ *ᵥ φ - d)
  simp only [star_trivial, Matrix.mulVec_sub, mulVec_inv_mulVec hm, dotProduct_sub, sub_dotProduct,
    dotProduct_mulVec_symm hm.isHermitian _ d] at h
  rw [Memory.share]
  linarith [dotProduct_comm φ d, dotProduct_comm φ ((1 + m.S)⁻¹ *ᵥ φ)]

/-- Auxiliary: if renaming the unknowns by `T` turns one memory and one question into another, the stated variances are
equal. -/
lemma share_of_same_problem {γ : ℝ} (hγ : 0 ≤ γ) {days days' : List (List (Lesson p))} {φ φ' : Fin (p + p) → ℝ}
    {T : (Fin p → ℂ) → Fin p → ℂ} (hT : Function.Surjective T) (hφ : ∀ θ, φ' ⬝ᵥ flat (T θ) = φ ⬝ᵥ flat θ)
    (hS : ∀ θ, flat (T θ) ⬝ᵥ (1 + (memory γ days').S) *ᵥ flat (T θ) = flat θ ⬝ᵥ (1 + (memory γ days).S) *ᵥ flat θ) :
    (memory γ days').share φ' = (memory γ days).share φ := by
  have hA (D : List (List (Lesson p))) : (1 + (memory γ D).S).PosDef := system_posDef hγ (nonneg_rows D)
  have hopt (D : List (List (Lesson p))) (ψ : Fin (p + p) → ℝ) : ∃ θ : Fin p → ℂ,
      2 * (ψ ⬝ᵥ flat θ) - flat θ ⬝ᵥ (1 + (memory γ D).S) *ᵥ flat θ = (memory γ D).share ψ := by
    refine ⟨unflat ((1 + (memory γ D).S)⁻¹ *ᵥ ψ), ?_⟩
    rw [flat_unflat, mulVec_inv_mulVec (hA D), dotProduct_comm _ ψ, Memory.share]
    ring
  apply le_antisymm
  · obtain ⟨θ', h⟩ := hopt days' φ'
    obtain ⟨θ, rfl⟩ := hT θ'
    rw [← h, hφ, hS]
    exact le_share (hA days) φ _
  · obtain ⟨θ, h⟩ := hopt days φ
    rw [← h, ← hφ, ← hS]
    exact le_share (hA days') φ' _

/-- **5, the stated uncertainty.** The variance that comes from not knowing the place is the same in every direction
(east, north or any other), so it is a circle, and it does not change when the frame is turned. -/
theorem stated_variance_is_a_circle {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson p))) (part : Fin p → Part) {t : ℂ}
    (ht : ‖t‖ = 1) (F : Fin p → ℂ) :
    (memory γ days).share (northRow F) = (memory γ days).share (eastRow F) ∧
    (∀ e : ℂ, ‖e‖ = 1 → (memory γ days).share (eastRow fun k => e * F k) = (memory γ days).share (eastRow F)) ∧
    (memory γ (days.map (·.map (Lesson.turn part t)))).share (eastRow fun k => (part k).turnFeature t * F k) =
      (memory γ days).share (eastRow F) := by
  have hone {c : ℂ} (hc : ‖c‖ = 1) : c * conj c = 1 := by rw [mul_conj', hc]; simp
  have hcircle (e : ℂ) (he : ‖e‖ = 1) :
      (memory γ days).share (eastRow fun k => e * F k) = (memory γ days).share (eastRow F) := by
    have hsum (G θ : Fin p → ℂ) : ∑ k, G k * (conj e * θ k) = conj e * ∑ k, G k * θ k := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
    refine share_of_same_problem hγ (T := fun θ k => conj e * θ k)
      (fun θ => ⟨fun k => e * θ k, funext fun k => by linear_combination θ k * hone he⟩) (fun θ => ?_) fun θ => ?_
    · rw [eastRow_dot, eastRow_dot]
      exact congrArg re (Finset.sum_congr rfl fun k _ => by linear_combination (F k * θ k) * hone he)
    · simp only [quadratic_form, hsum, norm_mul, norm_conj, he, one_mul]
  have hnorth : northRow F = eastRow fun k => -I * F k := by
    funext i
    refine Fin.addCases (fun k => ?_) (fun k => ?_) i <;>
      simp only [northRow, eastRow, Fin.append_left, Fin.append_right] <;> simp
  have hc (k : Fin p) : (part k).turnFeature t * conj ((part k).turnFeature t) = 1 :=
    hone ((part k).norm_turnFeature ht)
  have hsum (G θ : Fin p → ℂ) :
      ∑ k, (part k).turnFeature t * G k * (conj ((part k).turnFeature t) * θ k) = ∑ k, G k * θ k :=
    Finset.sum_congr rfl fun k _ => by linear_combination (G k * θ k) * hc k
  refine ⟨hnorth ▸ hcircle (-I) (by simp), hcircle, ?_⟩
  refine share_of_same_problem hγ (T := fun θ k => conj ((part k).turnFeature t) * θ k)
    (fun θ => ⟨fun k => (part k).turnFeature t * θ k, funext fun k => by linear_combination θ k * hc k⟩)
    (fun θ => ?_) fun θ => ?_
  · rw [eastRow_dot, eastRow_dot, hsum]
  · simp only [quadratic_form, agedSum_map, List.map_map, Function.comp_def, Lesson.turn, hsum, norm_mul, norm_conj,
      (part _).norm_turnFeature ht, one_mul]

/-- What the east component alone teaches about real scale factors. -/
def Lesson.east (o : Lesson p) : Obs p := ⟨fun k => (o.feature k).re, o.weight, o.resid.re⟩

/-- What the north component alone teaches about the same scale factors. -/
def Lesson.north (o : Lesson p) : Obs p := ⟨fun k => (o.feature k).im, o.weight, o.resid.im⟩

/-- What both components teach about them. -/
def Lesson.both (o : Lesson p) : List (Obs p) := [o.east, o.north]

/-- One over the variance that a memory states for its only coefficient. -/
noncomputable def precision (m : Memory 1) : ℝ := (m.share 1)⁻¹

/-- Auxiliary: the precision is one (the prior) plus the evidence. -/
lemma precision_eq (m : Memory 1) : precision m = 1 + m.S 0 0 := by
  simp [precision, Memory.share, Matrix.inv_subsingleton, dotProduct, Matrix.mulVec]

/-- Auxiliary: the evidence of the two components adds up. -/
lemma evidence_adds (γ : ℝ) (days : List (List (Lesson p))) :
    (Memory.run γ (days.map (·.flatMap Lesson.both))).S =
      (Memory.run γ (days.map (·.map Lesson.east))).S + (Memory.run γ (days.map (·.map Lesson.north))).S := by
  induction days using List.reverseRecOn with
  | nil => simp [Memory.run, Memory.empty]
  | append_singleton days day ih =>
    have hday : gram (day.flatMap Lesson.both) = gram (day.map Lesson.east) + gram (day.map Lesson.north) := by
      rw [gram, sum_flatMap, gram, gram, List.map_map, List.map_map, ← List.sum_map_add]
      simp [Lesson.both]
    simp only [List.map_append, List.map_cons, List.map_nil, run_concat, ih, hday, smul_add]
    abel

/-- **6.** With equal noise in both components, the precision of a scale factor learned from both is the sum of the
precisions learned from each one alone, minus one because the prior counts once and not twice; it is never less than
either of them. -/
theorem two_components_teach_one {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson 1))) :
    let both := Memory.run γ (days.map (·.flatMap Lesson.both))
    let east := Memory.run γ (days.map (·.map Lesson.east))
    let north := Memory.run γ (days.map (·.map Lesson.north))
    precision both = precision east + precision north - 1 ∧
      precision east ≤ precision both ∧ precision north ≤ precision both := by
  have key (f : Lesson 1 → Obs 1) (hf : ∀ o, 0 ≤ (f o).weight) : 0 ≤ (Memory.run γ (days.map (·.map f))).S 0 0 :=
    (run_posSemidef hγ (by simp [NonnegWeights, hf])).diag_nonneg
  have he := key Lesson.east fun o => o.weight_nonneg
  have hn := key Lesson.north fun o => o.weight_nonneg
  simp only [precision_eq, evidence_adds, Matrix.add_apply]
  exact ⟨by ring, by linarith, by linarith⟩

/-- Auxiliary: with one complex coefficient, the evidence about its two real parts is equal and does not mix. -/
lemma memory_one (γ : ℝ) (days : List (List (Lesson 1))) :
    (memory γ days).S = (Memory.run γ (days.map (·.flatMap Lesson.both))).S 0 0 • 1 := by
  induction days using List.reverseRecOn with
  | nil => simp [memory, Memory.run, Memory.empty]
  | append_singleton days day ih =>
    have hday : gram (day.flatMap Lesson.rows) = gram (day.flatMap Lesson.both) 0 0 • 1 := by
      induction day with
      | nil => simp [gram]
      | cons o day ihd =>
        have hsplit {r : ℕ} (l l' : List (Obs r)) : gram (l ++ l') = gram l + gram l' := by simp [gram]
        rw [List.flatMap_cons, List.flatMap_cons, hsplit, hsplit, ihd, Matrix.add_apply, add_smul]
        congr 1
        ext i j
        fin_cases i <;> fin_cases j <;>
          simp [gram, Lesson.rows, Lesson.both, Lesson.east, Lesson.north, eastRow, northRow, Matrix.vecMulVec_apply,
            Fin.append, Fin.addCases] <;>
          ring
    rw [memory] at ih ⊢
    simp only [List.map_append, List.map_cons, List.map_nil, run_concat, ih, hday, Matrix.add_apply, Matrix.smul_apply,
      smul_smul, ← add_smul, smul_eq_mul]

/-- **6, for a complex coefficient.** With one complex coefficient, learning the turning too (its imaginary part, read
by `northRow 1`) leaves the exposure (its real part, read by `eastRow 1`) as certain as if it were learned alone. -/
theorem turning_costs_nothing (γ : ℝ) (days : List (List (Lesson 1))) :
    let alone := Memory.run γ (days.map (·.flatMap Lesson.both))
    (memory γ days).share (eastRow 1) = alone.share 1 ∧ (memory γ days).share (northRow 1) = alone.share 1 := by
  intro alone
  have h1 : alone.share 1 = (1 + alone.S 0 0)⁻¹ := by rw [← precision_eq, precision, inv_inv]
  have h2 (φ : Fin (1 + 1) → ℝ) (hφ : φ ⬝ᵥ φ = 1) : (memory γ days).share φ = (1 + alone.S 0 0)⁻¹ := by
    have hA : 1 + (memory γ days).S = (1 + alone.S 0 0) • 1 := by rw [memory_one, add_smul, one_smul]
    have hinv : (1 + (memory γ days).S)⁻¹ = (1 + alone.S 0 0)⁻¹ • 1 := by
      rw [hA]
      obtain h | h := eq_or_ne (1 + alone.S 0 0) 0
      · simp [h]
      · exact Matrix.inv_eq_right_inv (by simp [h])
    rw [Memory.share, hinv, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, hφ, smul_eq_mul, mul_one]
  rw [h1, h2, h2]
  · exact ⟨rfl, rfl⟩
  all_goals
    simp only [northRow, eastRow, dotProduct, Fin.sum_univ_add, Fin.append_left, Fin.append_right]
    simp

/-- The same past hour without the last `q` features (for example without the axis part). -/
def Lesson.first (o : Lesson (p + q)) : Lesson p :=
  ⟨fun k => o.feature (Fin.castAdd q k), o.weight, o.weight_nonneg, o.resid⟩

/-- **7.** With zeros in the extra coefficients the larger memory is the smaller one, so its best ridge objective on the
past is never larger. -/
theorem contains_old_rules {γ : ℝ} (hγ : 0 ≤ γ) (days : List (List (Lesson (p + q)))) :
    (∀ θ : Fin p → ℂ, objective γ days (Fin.append θ 0) = objective γ (days.map (·.map Lesson.first)) θ) ∧
      objective γ days (coef γ days) ≤
        objective γ (days.map (·.map Lesson.first)) (coef γ (days.map (·.map Lesson.first))) := by
  have h (θ : Fin p → ℂ) : objective γ days (Fin.append θ 0) = objective γ (days.map (·.map Lesson.first)) θ := by
    rw [objective, objective, pastError_map γ days Lesson.first (θ := Fin.append θ 0) fun o => ?_]
    · simp [Fin.sum_univ_add]
    · simp [Lesson.first, Fin.sum_univ_add]
  exact ⟨h, h _ ▸ objective_coef_le hγ days _⟩

/-- **A caution for 7.** The ridge objective cannot get worse, but the plain past error, without the penalty, can go up
when a part is added. -/
theorem past_error_can_grow : ∃ days : List (List (Lesson (1 + 1))),
    pastError 1 (days.map (·.map Lesson.first)) (coef 1 (days.map (·.map Lesson.first))) <
      pastError 1 days (coef 1 days) := by
  let days : List (List (Lesson (1 + 1))) := [[⟨![3, 1], 1, zero_le_one, 21⟩, ⟨![0, 1], 1, zero_le_one, 0⟩]]
  have hbig : coef 1 days = ![6, 1] := by
    by_contra h
    have := coef_is_the_only_best_fit zero_le_one _ (Ne.symm h)
    revert this
    generalize coef 1 days = θ
    simp [objective, pastError, agedSum, days, Fin.sum_univ_two, Complex.sq_norm, normSq_apply]
    nlinarith [sq_nonneg ((θ 0).re - 6), sq_nonneg ((θ 1).re - 1), sq_nonneg (3 * ((θ 0).re - 6) + ((θ 1).re - 1)),
      sq_nonneg (θ 0).im, sq_nonneg (θ 1).im, sq_nonneg (3 * (θ 0).im + (θ 1).im)]
  have hsmall : coef 1 (days.map (·.map Lesson.first)) = ![(63 / 10 : ℂ)] := by
    by_contra h
    have := coef_is_the_only_best_fit zero_le_one _ (Ne.symm h)
    revert this
    generalize coef 1 (days.map (·.map Lesson.first)) = θ
    simp [objective, pastError, agedSum, days, Lesson.first, Complex.sq_norm, normSq_apply]
    nlinarith [sq_nonneg ((θ 0).re - 63 / 10), sq_nonneg (θ 0).im]
  refine ⟨days, ?_⟩
  rw [hbig, hsmall]
  simp [pastError, agedSum, days, Lesson.first, Fin.sum_univ_two, Complex.sq_norm, normSq_apply]
  norm_num

end Place

/-! ## Part 3: the whole model -/

section Model

open MasterApprentice

variable {p : ℕ} {X : Type*}

/-- One past hour of a place: forecast wind, observed wind, and the numbers that do not depend on the frame. -/
structure Hour (X : Type*) where
  forecast : ℂ
  observed : ℂ
  scalars : X

/-- The same hour in a frame turned by `t`. -/
def Hour.turn (t : ℂ) (o : Hour X) : Hour X := ⟨t * o.forecast, t * o.observed, o.scalars⟩

/-- The same hour seen in a mirror. -/
def Hour.mirror (o : Hour X) : Hour X := ⟨conj o.forecast, conj o.observed, o.scalars⟩

/-- What the small network shared by all places returns: real numbers computed from the forecast speed and the scalars.
Nothing else is assumed about it. -/
structure Net (p : ℕ) (X : Type*) where
  f₁ : ℝ → X → ℝ
  f₂ : ℝ → X → ℝ
  part : Fin p → Part
  size : Fin p → ℝ → X → ℝ
  weight : ℝ → X → ℝ
  weight_nonneg : ∀ r s, 0 ≤ weight r s

namespace Net

/-- The shared correction `n (f₁ + i h f₂)`. -/
noncomputable def shared (N : Net p X) (h : ℤˣ) (V : ℂ) (s : X) : ℂ :=
  V / ‖V‖ * (N.f₁ ‖V‖ s + I * (h : ℤ) * N.f₂ ‖V‖ s)

/-- The features `ψ n`, `χ conj n` and `ω` of the place coefficients. -/
noncomputable def feature (N : Net p X) (V : ℂ) (s : X) (k : Fin p) : ℂ :=
  N.size k ‖V‖ s * (N.part k).along (V / ‖V‖)

/-- What the memory stores of a past hour. -/
noncomputable def lesson (N : Net p X) (h : ℤˣ) (o : Hour X) : Lesson p :=
  ⟨N.feature o.forecast o.scalars, N.weight ‖o.forecast‖ o.scalars, N.weight_nonneg _ _,
    o.observed - (o.forecast + N.shared h o.forecast o.scalars)⟩

/-- The forecast of the model: mean of the public models, shared correction, correction of the place. -/
noncomputable def forecast (N : Net p X) (h : ℤˣ) (γ : ℝ) (past : List (List (Hour X))) (V : ℂ) (s : X) : ℂ :=
  V + N.shared h V s + correction γ (past.map (·.map (N.lesson h))) (N.feature V s)

end Net

/-- **The model does not know where north is.** Whatever the network returns, turning all winds of the past and the
present forecast by one angle turns the final forecast by that angle. -/
theorem model_turns_with_the_frame (N : Net p X) (h : ℤˣ) {γ : ℝ} (hγ : 0 ≤ γ) (past : List (List (Hour X)))
    {t : ℂ} (ht : ‖t‖ = 1) (V : ℂ) (s : X) :
    N.forecast h γ (past.map (·.map (Hour.turn t))) (t * V) s = t * N.forecast h γ past V s := by
  have hshared (V : ℂ) (s : X) : N.shared h (t * V) s = t * N.shared h V s := by
    simp only [Net.shared, norm_mul, ht, one_mul, mul_div_assoc, mul_assoc]
  have hfeature (V : ℂ) (s : X) : N.feature (t * V) s = fun k => (N.part k).turnFeature t * N.feature V s k := by
    funext k
    simp only [Net.feature, norm_mul, ht, one_mul, mul_div_assoc]
    cases N.part k <;> simp only [Part.along, Part.turnFeature, map_mul] <;> ring
  have hlesson (o : Hour X) : N.lesson h (o.turn t) = (N.lesson h o).turn N.part t := by
    simp only [Net.lesson, Lesson.turn, Hour.turn, hfeature, hshared, norm_mul, ht, one_mul, mul_sub, mul_add]
  have hpast : (past.map (·.map (Hour.turn t))).map (·.map (N.lesson h)) =
      (past.map (·.map (N.lesson h))).map (·.map (Lesson.turn N.part t)) := by
    simp only [List.map_map, Function.comp_def, hlesson]
  rw [Net.forecast, hpast, hfeature, (memory_turns_with_the_frame hγ _ N.part ht).2, hshared, Net.forecast, mul_add,
    mul_add]

/-- **The model obeys the mirror.** The mirror image of a place, in the other hemisphere, gets the mirror image of the
forecast. -/
theorem model_in_the_mirror (N : Net p X) (h : ℤˣ) {γ : ℝ} (hγ : 0 ≤ γ) (past : List (List (Hour X))) (V : ℂ)
    (s : X) : N.forecast (-h) γ (past.map (·.map Hour.mirror)) (conj V) s = conj (N.forecast h γ past V s) := by
  have hshared (V : ℂ) (s : X) : N.shared (-h) (conj V) s = conj (N.shared h V s) := by simp [Net.shared]
  have hfeature (V : ℂ) (s : X) : N.feature (conj V) s = fun k => conj (N.feature V s k) := by
    funext k
    simp only [Net.feature, norm_conj]
    cases N.part k <;> simp [Part.along]
  have hlesson (o : Hour X) : N.lesson (-h) o.mirror = (N.lesson h o).mirror := by
    simp only [Net.lesson, Lesson.mirror, Hour.mirror, hfeature, hshared, norm_conj, map_sub, map_add]
  have hpast : (past.map (·.map Hour.mirror)).map (·.map (N.lesson (-h))) =
      (past.map (·.map (N.lesson h))).map (·.map Lesson.mirror) := by
    simp only [List.map_map, Function.comp_def, hlesson]
  rw [Net.forecast, hpast, hfeature, (memory_in_the_mirror hγ _).2, hshared, Net.forecast, map_add, map_add]

/-- **7, zero coefficients.** With zero coefficients, as in a place without history, the model gives back the shared
forecast. -/
theorem zero_coefficients_give_the_shared_forecast (N : Net p X) (h : ℤˣ) (γ : ℝ) (V : ℂ) (s : X) :
    (∀ past, coef γ (past.map (·.map (N.lesson h))) = 0 → N.forecast h γ past V s = V + N.shared h V s) ∧
      N.forecast h γ [] V s = V + N.shared h V s := by
  have hzero (past : List (List (Hour X))) (hc : coef γ (past.map (·.map (N.lesson h))) = 0) :
      N.forecast h γ past V s = V + N.shared h V s := by
    simp [Net.forecast, correction, hc]
  refine ⟨hzero, hzero [] ?_⟩
  funext k
  apply Complex.ext <;> simp [coef, unflat, memory, Memory.run, Memory.empty, Memory.coef]

end Model

end Wind

/-! ## Axioms used by each theorem -/

#print axioms Wind.real_linear_form
#print axioms Wind.exposure_turning_channelling
#print axioms Wind.no_channelling
#print axioms Wind.frame_indifferent_form
#print axioms Wind.mirror_removes_turning
#print axioms Wind.no_hemisphere_no_turning
#print axioms Wind.equivariant_vector_form
#print axioms Wind.no_shared_correction_in_calm
#print axioms Wind.shared_correction_form
#print axioms Wind.no_turning_on_the_equator
#print axioms Wind.many_vectors_form
#print axioms Wind.real_rows_same_problem
#print axioms Wind.coef_is_the_only_best_fit
#print axioms Wind.linear_answer_has_three_parts
#print axioms Wind.memory_turns_with_the_frame
#print axioms Wind.memory_in_the_mirror
#print axioms Wind.prior_turns_into_itself
#print axioms Wind.stated_variance_is_a_circle
#print axioms Wind.two_components_teach_one
#print axioms Wind.turning_costs_nothing
#print axioms Wind.contains_old_rules
#print axioms Wind.past_error_can_grow
#print axioms Wind.model_turns_with_the_frame
#print axioms Wind.model_in_the_mirror
#print axioms Wind.zero_coefficients_give_the_shared_forecast
