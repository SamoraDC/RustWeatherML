import Formal.QuantileAudit

/-!
For a fixed set of forecasts a missing reading need not be imputed.
The difference of absolute losses is bounded and piecewise affine on
the *entire* line. For CRPS a separate interpolation argument bounds
the search for a possible common reading across leads.
-/
open QuantileAudit Finset
namespace SensorGaps
noncomputable section
variable {I : Type} [Fintype I]

/-- Outside the outer knots of a pair, the change in the observation
cancels exactly, although either individual loss can be arbitrarily large. -/
theorem left {a b l y : ℝ} (ha : l ≤ a) (hb : l ≤ b) (hy : y ≤ l) :
    point a b y = point a b l := by
  unfold point
  rw [abs_of_nonneg (sub_nonneg.mpr (hy.trans ha)),
      abs_of_nonneg (sub_nonneg.mpr (hy.trans hb)),
      abs_of_nonneg (sub_nonneg.mpr ha),abs_of_nonneg (sub_nonneg.mpr hb)]
  ring

theorem right {a b r y : ℝ} (ha : a ≤ r) (hb : b ≤ r) (hy : r ≤ y) :
    point a b y = point a b r := by
  unfold point
  rw [abs_of_nonpos (sub_nonpos.mpr (ha.trans hy)),
      abs_of_nonpos (sub_nonpos.mpr (hb.trans hy)),
      abs_of_nonpos (sub_nonpos.mpr ha),abs_of_nonpos (sub_nonpos.mpr hb)]
  ring

def total (a b : I → ℝ) (y : ℝ) := ∑ i,point (a i) (b i) y

theorem scale (a b : I → ℝ) (y : ℝ) :
    gain (fun _ => 20) a b y = 20 * total a b y := by
  unfold gain total
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [median,median]
  unfold point
  ring

/-- Testing only the original knots is necessary and sufficient.
The program uses I=Fin 3 and divides totals by three afterwards. -/
theorem all_temperatures (a b : I → ℝ) (C : Finset ℝ) {L U A B : ℝ}
    (cL : L ∈ C) (cU : U ∈ C) (inC : ∀ t ∈ C, L ≤ t ∧ t ≤ U)
    (ha : ∀ i, a i ∈ C) (hb : ∀ i, b i ∈ C) :
    (∀ t ∈ C, A ≤ total a b t ∧ total a b t ≤ B) ↔
    (∀ y : ℝ, A ≤ total a b y ∧ total a b y ≤ B) := by
  refine ⟨?_, fun h t _ => h t⟩
  intro h y
  rcases le_total y L with h₁|h₁
  · have e : total a b y = total a b L := by
      apply sum_congr rfl
      intro i _
      exact left (inC _ (ha i)).1 (inC _ (hb i)).1 h₁
    rw [e]
    exact h _ cL
  rcases le_total U y with h₂|h₂
  · have e : total a b y = total a b U := by
      apply sum_congr rfl
      intro i _
      exact right (inC _ (ha i)).2 (inC _ (hb i)).2 h₂
    rw [e]
    exact h _ cU
  have hk (t : ℝ) (ht : t ∈ C) :
      20*A ≤ gain (fun _ => 20) a b t ∧ gain (fun _ => 20) a b t ≤ 20*B := by
    rw [scale]
    constructor <;> linarith [h t ht]
  have r := knots _ a b C cL cU inC (fun i _ _ => ha i) (fun i _ _ => hb i) hk y h₁ h₂
  rw [scale] at r
  constructor <;> linarith

theorem coarse (a b y : ℝ) : |point a b y| ≤ |a-b| := by
  have h := abs_abs_sub_abs_le_abs_sub (a-y) (b-y)
  rwa [show a-y-(b-y) = a-b by ring] at h

/-- Lower and upper CDFs of two continuous distribution functions
suffice to bound the derivative of the CRPS difference. -/
theorem derivatives {a b a₀ b₀ a₁ b₁ : ℝ}
    (ha : a₀ ≤ a ∧ a ≤ a₁) (hb : b₀ ≤ b ∧ b ≤ b₁) :
    2*(a₀-b₁) ≤ (2*a-1)-(2*b-1) ∧ (2*a-1)-(2*b-1) ≤ 2*(a₁-b₀) := by
  constructor <;> linarith

/-- x and y are distances to the ends. A,B are endpoint values,
q is the unknown interior value. Only bounds on secant slopes enter.
The maximum interpolation error is at most (x+y)*(M-m)/4. -/
theorem bracket {x y A B q m M : ℝ}
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hw : 0 < x+y) (hb : m ≤ M)
    (hl : m*x ≤ q-A ∧ q-A ≤ M*x)
    (hr : m*y ≤ B-q ∧ B-q ≤ M*y) :
    min A B - (x+y)*(M-m)/4 ≤ q ∧ q ≤ max A B + (x+y)*(M-m)/4 := by
  have h : (M-m)*x*y ≤ (x+y)*((x+y)*(M-m)/4) := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hb) (sq_nonneg (x-y))]
  constructor
  · apply le_of_mul_le_mul_left _ hw
    nlinarith [mul_le_mul_of_nonneg_left hl.1 hy, mul_le_mul_of_nonneg_left hr.2 hx,
      mul_le_mul_of_nonneg_left (min_le_left A B) hy,
      mul_le_mul_of_nonneg_left (min_le_right A B) hx]
  · apply le_of_mul_le_mul_left _ hw
    nlinarith [mul_le_mul_of_nonneg_left hl.2 hy, mul_le_mul_of_nonneg_left hr.1 hx,
      mul_le_mul_of_nonneg_left (le_max_left A B) hy,
      mul_le_mul_of_nonneg_left (le_max_right A B) hx]

/-- Aggregation does not require an independence assumption. -/
theorem aggregate (v lo hi : I → ℝ) (h : ∀ i, lo i ≤ v i ∧ v i ≤ hi i) :
    (∑ i, lo i) ≤ ∑ i,v i ∧ (∑ i, v i) ≤ ∑ i,hi i :=
  ⟨sum_le_sum fun i _ => (h i).1, sum_le_sum fun i _ => (h i).2⟩

end
end SensorGaps
