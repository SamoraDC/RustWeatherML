import Formal.Slopes

/-!
# Penalized response to a revision and limits on transporting the response

Exact-real, weighted, finite-sample statements. Residuals are the learner's clipped
training responses. The interval scores and held-out observations are separate tests.
The portable step can be wrong if the new anchor already uses the same revisions.
-/

namespace Revision
open Matrix
noncomputable section
variable {p n : ℕ}
local notation "V" => Fin p → ℝ
local notation "M" => Matrix (Fin p) (Fin p) ℝ

def gram (x : Fin n → V) (w : Fin n → ℝ) : M := ∑ i, w i • vecMulVec (x i) (x i)

theorem gram_psd (x : Fin n → V) {w : Fin n → ℝ} (h : ∀ i, 0 ≤ w i) :
    (gram x w).PosSemidef := by
  unfold gram
  exact posSemidef_sum _ fun j _ => (posSemidef_vecMulVec_self_star (x j)).smul (h j)

def system (G C : M) (κ δ₀ : ℝ) : M := G + κ • C + δ₀ • (1 : M)

/-- G is the Gram matrix of innovations, C that of centered cell slopes.
A positive diagonal makes the system positive definite even with repeated columns. -/
theorem well_posed {G C : M} (hg : G.PosSemidef) (hc : C.PosSemidef)
    {κ δ₀ : ℝ} (hk : 0 ≤ κ) (hl : 0 < δ₀) : (system G C κ δ₀).PosDef := by
  unfold system
  rw [add_comm]
  exact (PosDef.one.smul hl).add_posSemidef (hg.add (hc.smul hk))

/-- The residualized columns are *not* orthogonal for positive ridge. -/
theorem projection_defect {S : M} (γ r : V) (ρ : ℝ) (h : (S + ρ • (1 : M)) *ᵥ γ = r) :
    r - S *ᵥ γ = ρ • γ := by
  rw [← h,add_mulVec,smul_mulVec,one_mulVec]
  abel

def gain (a : V) (G : M) (c : V) : ℝ := 2 * (c ⬝ᵥ a) - c ⬝ᵥ (G *ᵥ c)

/-- The finite-sample identity checked after the location and scale solves. -/
theorem solved_gain {a c : V} {G C : M} {κ δ₀ : ℝ}
    (h : system G C κ δ₀ *ᵥ c = a) :
    gain a G c = c ⬝ᵥ a + κ * (c ⬝ᵥ C *ᵥ c) + δ₀ * (c ⬝ᵥ c) := by
  rw [← h]
  simp only [gain, system, add_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
  ring

theorem squared_loss_reduction (e u : ℝ) : e^2 - (e-u)^2 = 2*e*u-u^2 := by ring

/-- In the training problem no other coefficient vector can have a larger
penalized response. The exact gap lower-bounds coefficient error. -/
theorem optimum {a c : V} {G C : M} {κ δ₀ : ℝ} (hg : G.PosSemidef)
    (hc : C.PosSemidef) (hk : 0 ≤ κ)
    (h : system G C κ δ₀ *ᵥ c = a) (b : V) :
    δ₀ * ((b-c) ⬝ᵥ (b-c)) ≤ gain a (system G C κ δ₀) c - gain a (system G C κ δ₀) b := by
  let A := system G C κ δ₀
  have hx := hg.add (hc.smul hk)
  have hsym : A.IsHermitian := by
    unfold A system
    exact hx.isHermitian.add (by simp [IsHermitian])
  have cross : c ⬝ᵥ A *ᵥ b = b ⬝ᵥ A *ᵥ c := by
    exact MasterApprentice.dotProduct_mulVec_symm hsym c b
  have lower : δ₀ * ((b-c) ⬝ᵥ (b-c)) ≤ (b-c) ⬝ᵥ A *ᵥ (b-c) :=
    WeatherSlopes.noisy_system hx δ₀ (b-c)
  change _ ≤ gain a A c - gain a A b
  rw [← h]
  apply lower.trans
  change _ ≤ gain (A *ᵥ c) A c - gain (A *ᵥ c) A b
  simp only [gain,mulVec_sub,sub_dotProduct,dotProduct_sub,cross]
  linarith

/-- Exact cost of moving from one anchor to another for the same fixed step. -/
theorem changed_anchor (e step difference : ℝ) :
    (e-difference)^2 - (e-difference-step)^2 =
    e^2 - (e-step)^2 - 2*step*difference := by ring

/-- A pre-forecast veto when an independently justified upper bound on
the cross-term is larger than the claimed training gain. -/
theorem transfer_condition {baseGain cross upper : ℝ} (h : cross ≤ upper)
    (margin : 2*upper < baseGain) : 0 < baseGain - 2*cross := by linarith

theorem already_corrected :
    ∃ e step other : ℝ, e^2 - (e-step)^2 > 0 ∧
    (e-other)^2 - (e-other-step)^2 < 0 := by
  exact ⟨1,1,1,by norm_num,by norm_num⟩

theorem positive_scale {s δ : ℝ} (h : 0 < s) (lo : -(1/4) ≤ δ) (hi : δ ≤ 1/4) :
    0 < s*(1+δ) ∧ 3*s/4 ≤ s*(1+δ) ∧ s*(1+δ) ≤ 5*s/4 := by
  have a := mul_le_mul_of_nonneg_left lo h.le
  have b := mul_le_mul_of_nonneg_left hi h.le
  constructor
  · nlinarith
  · constructor <;> nlinarith

/-- Given a bound on how much the revision can move an issued point, a
threshold strictly outside that band cannot be crossed by this step alone. -/
theorem cannot_cross {x t δ : ℝ} (hu : δ ≤ 1) (h : x+1 < t) : x+δ < t := by linarith

end
end Revision
