import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Formal.Apprentice

open MeasureTheory Matrix

namespace MasterApprentice

structure World (p n : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) where
  dir : Fin n → Fin p → ℝ
  noise : Fin n → ℝ
  noise_pos : ∀ i, 0 < noise i
  d : Fin p → Ω → ℝ
  e : Fin n → Ω → ℝ
  d_mem : ∀ k, MemLp (d k) 2 μ
  e_mem : ∀ i, MemLp (e i) 2 μ
  d_cov : ∀ j k, ∫ ω, d j ω * d k ω ∂μ = if j = k then 1 else 0
  e_cov : ∀ i j, ∫ ω, e i ω * e j ω ∂μ = if i = j then noise i else 0
  de_cov : ∀ k i, ∫ ω, d k ω * e i ω ∂μ = 0

namespace World

variable {p n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (W : World p n μ)

def resid (i : Fin n) (ω : Ω) : ℝ := (∑ k, W.dir i k * W.d k ω) + W.e i ω

def truth (φ : Fin p → ℝ) (ω : Ω) : ℝ := ∑ k, φ k * W.d k ω

noncomputable def mse (a : Fin n → ℝ) (φ : Fin p → ℝ) : ℝ :=
  ∫ ω, ((∑ i, a i * W.resid i ω) - W.truth φ ω) ^ 2 ∂μ

noncomputable def hours (ω : Ω) : List (Obs p) :=
  List.ofFn fun i => ⟨W.dir i, (W.noise i)⁻¹, W.resid i ω⟩

noncomputable def memory (ω : Ω) : Memory p := (W.hours ω).foldl Memory.learn Memory.empty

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
  simp_rw [integral_const_mul, hcov]
  simp
  ring

/-- Exact expected squared error of any linear rule. -/
theorem mse_eq (a : Fin n → ℝ) (φ : Fin p → ℝ) :
    W.mse a φ = (∑ k, ((∑ i, a i * W.dir i k) - φ k) ^ 2) + ∑ i, W.noise i * a i ^ 2 := by
  have h := integral_sq_sum (X := Sum.elim W.d W.e) (v := Sum.elim 1 W.noise)
    (Sum.forall.2 ⟨W.d_mem, W.e_mem⟩)
    (by
      rintro (j | i) (k | l)
      · simpa using W.d_cov j k
      · simpa using W.de_cov j l
      · simpa [mul_comm] using W.de_cov k i
      · simpa using W.e_cov i l)
    (Sum.elim (fun k => (∑ i, a i * W.dir i k) - φ k) a)
  simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Pi.one_apply, one_mul] at h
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
    | nil => simp
    | cons o l ih => intro m; simp [ih, Memory.learn, add_assoc]
  simp [memory, hours, h, Memory.empty, List.map_ofFn, List.sum_ofFn]

/-- The system solved by the apprentice is positive definite, hence invertible. -/
theorem system_posDef : (1 + ∑ j, (W.noise j)⁻¹ • vecMulVec (W.dir j) (W.dir j)).PosDef :=
  PosDef.one.add_posSemidef <| posSemidef_sum _ fun j _ =>
    (by simpa using posSemidef_vecMulVec_self_star (W.dir j) : (vecMulVec (W.dir j) (W.dir j)).PosSemidef).smul
      (inv_nonneg.2 (W.noise_pos j).le)

end World

end MasterApprentice

#print axioms MasterApprentice.World.mse_eq
example : (1:ℕ) = 2 := by rfl
