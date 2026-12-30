import Formal.Apprentice

/-!
# Checks for the reverse pass and for a noisy linear solve

All identities are over the reals. The perturbation equality needs two primal solutions
and no differentiability assumption. The tangent equalities explicitly assume the
linearised primal equation. They check the transposed linear solve and the factors
of two in the Rust update, not floating point instructions or the entire network.
-/

open Matrix MasterApprentice

namespace WeatherSlopes
variable {p : ℕ}
local notation "V" => Fin p → ℝ
local notation "M" => Matrix (Fin p) (Fin p) ℝ

/-- Move a symmetric solve across the inner product. -/
theorem pull {A : M} (sym : A.IsHermitian) {u φ x : V} (hu : A *ᵥ u = φ) :
    φ ⬝ᵥ x = u ⬝ᵥ (A *ᵥ x) := by
  rw [dotProduct_mulVec_symm sym u x, hu, dotProduct_comm]

/-- Exact change in a forecast. The final term is what a first-order calculation drops. -/
theorem finite_change {A B : M} (sym : A.IsHermitian)
    {b db d next u φ : V} (hu : A *ᵥ u = φ) (hd : A *ᵥ d = b)
    (hn : (A + B) *ᵥ next = b + db) :
    φ ⬝ᵥ (next - d) =
      u ⬝ᵥ (db - B *ᵥ d) - u ⬝ᵥ (B *ᵥ (next - d)) := by
  have eq : A *ᵥ next = b + db - B *ᵥ next :=
    eq_sub_of_add_eq (by rw [← add_mulVec, hn])
  rw [pull sym hu, mulVec_sub, eq, hd, mulVec_sub]
  simp only [dotProduct_sub, dotProduct_add]
  ring

/-- The reverse mean update uses the adjoint solution, with a symmetric matrix gradient. -/
theorem location {A D : M} (sym : A.IsHermitian) (paired : D.IsHermitian)
    {d dd u φ dφ db : V} (hu : A *ᵥ u = φ) (hh : A *ᵥ dd = db - D *ᵥ d) :
    dφ ⬝ᵥ d + φ ⬝ᵥ dd =
      dφ ⬝ᵥ d + u ⬝ᵥ db - (u ⬝ᵥ (D *ᵥ d) + d ⬝ᵥ (D *ᵥ u)) / 2 := by
  rw [pull sym hu, hh, dotProduct_sub, dotProduct_mulVec_symm paired d u]
  ring

/-- For the variance projection both occurrences of the moving direction contribute. -/
theorem variance {A D : M} (sym : A.IsHermitian)
    {u du φ dφ : V} (hu : A *ᵥ u = φ) (hh : A *ᵥ du = dφ - D *ᵥ u) :
    dφ ⬝ᵥ u + φ ⬝ᵥ du = 2 * (u ⬝ᵥ dφ) - u ⬝ᵥ (D *ᵥ u) := by
  rw [pull sym hu, hh, dotProduct_sub, dotProduct_comm dφ u]
  ring

/-- Matrix part of the adjoint of a rank-one memory update. -/
theorem outer_adjoint {G : M} (sym : G.IsHermitian) (x dx : V) (w dw : ℝ) :
    dw * (x ⬝ᵥ (G *ᵥ x)) + w * (x ⬝ᵥ (G *ᵥ dx) + dx ⬝ᵥ (G *ᵥ x))
      = dw * (x ⬝ᵥ (G *ᵥ x)) + 2 * w * (dx ⬝ᵥ (G *ᵥ x)) := by
  rw [dotProduct_mulVec_symm sym x dx]
  ring

/-- The residual is observation minus baseline. Its contribution to the latter changes sign. -/
theorem residual_adjoint (w dw r dbase a da : ℝ) :
    dw * (r*a) + w * ((-dbase)*a + r*da) =
      dw*r*a - dbase*(w*a) + w*r*da := by ring

/-- d(log w) = d(log worth) - 2 d(spread)/spread. -/
theorem weight_chain {σ κ : ℝ} (hs : 0 < σ) (ds dk : ℝ) :
    κ*dk/σ^2 - κ*(2*σ*ds)/(σ^2)^2 = (κ/σ^2)*(dk-2*ds/σ) := by
  field_simp

/-- Fading accumulated evidence does not fade the identity prior of the next solve. -/
theorem restored_prior (S H : M) (g : ℝ) :
    (1 : M) + (g • S + H) = (1-g) • (1 : M) + g • (1 + S) + H := by
  rw [smul_add, sub_smul, one_smul]
  abel

/-- An approximate solution is close to the exact solution if a lower spectral
bound is available. The statement is on the true residual, not its rounded proxy. -/
theorem residual_bound {A : M} {κ : ℝ} (hk : 0 ≤ κ)
    (lower : ∀ x : V, κ * (x ⬝ᵥ x) ≤ x ⬝ᵥ (A *ᵥ x)) {b x : V}
    (h : A *ᵥ x = b) (candidate : V) :
    κ^2 * ((candidate - x) ⬝ᵥ (candidate - x)) ≤
      (A *ᵥ candidate - b) ⬝ᵥ (A *ᵥ candidate - b) := by
  let e := candidate - x
  have he : A *ᵥ e = A *ᵥ candidate - b := by unfold e; rw [mulVec_sub, h]
  rw [← he]
  change κ^2 * (e ⬝ᵥ e) ≤ _
  have h₁ := mul_le_mul_of_nonneg_left (lower e) hk
  have h₂ : 0 ≤ (A *ᵥ e - κ • e) ⬝ᵥ (A *ᵥ e - κ • e) := by
    simpa using dotProduct_star_self_nonneg (A *ᵥ e - κ • e)
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul,
    dotProduct_comm (A *ᵥ e) e] at h₂
  linarith

/-- For a positive semidefinite covariance, the diagonal noise supplies that bound. -/
theorem noisy_system {K : M} (psd : K.PosSemidef) (noise : ℝ) (x : V) :
    noise * (x ⬝ᵥ x) ≤ x ⬝ᵥ ((K + noise • (1 : M)) *ᵥ x) := by
  have h : 0 ≤ x ⬝ᵥ K *ᵥ x := by simpa using psd.dotProduct_mulVec_nonneg x
  rw [add_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
  linarith

/-- With no lower bound, zero residual alone cannot distinguish solutions. -/
theorem zero_noise_failure :
    ∃ x y : ℝ, x ≠ y ∧ 0 * x = 0 * y := by exact ⟨0, 1, by norm_num, by ring⟩

end WeatherSlopes
