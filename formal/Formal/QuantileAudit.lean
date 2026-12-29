import Mathlib.Tactic

/-!
Paired verification with exactly one actual value per station and
valid time. Loss has units of 20 times the doubled pinball score.
Summing the five scores gives 100 times the WIS. The endpoint
calculation is exact on the continuum after quantizing forecasts.
-/
namespace QuantileAudit
open Finset
noncomputable section

def loss (k q y : ℝ) := k*(y-q) + 40*max (q-y) 0

theorem two_sides (k q y : ℝ) :
    loss k q y = if q ≤ y then k*(y-q) else (40-k)*(q-y) := by
  unfold loss
  split
  · rw [max_eq_right (by linarith : q-y ≤ 0)]
    ring
  · rw [max_eq_left (by linarith : 0 ≤ q-y)]
    ring

theorem median (q y : ℝ) : loss 20 q y = 20*|q-y| := by
  rw [two_sides]
  split
  · rw [abs_of_nonpos (by linarith : q-y ≤ 0)]
    ring
  · rw [abs_of_nonneg (by linarith : 0 ≤ q-y)]
    ring

theorem interval (k l u y : ℝ) :
    loss k l y + loss (40-k) u y =
      k*(u-l) + 40*(max (l-y) 0 + max (y-u) 0) := by
  unfold loss
  rcases le_total u y with h|h
  · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]
    ring
  · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h)]
    ring

theorem wis (a b m c d y : ℝ) :
    loss 1 a y + loss 4 b y + loss 20 m y + loss 36 c y + loss 39 d y =
    20*|m-y| + (d-a) + 4*(c-b) +
      40*(max (a-y) 0 + max (y-d) 0 + max (b-y) 0 + max (y-c) 0) := by
  have h₁ := interval 1 a d y
  have h₄ := interval 4 b c y
  norm_num at h₁ h₄
  linarith [median m y]

/-- Same level for both forecasts. Its linear slope cancels even when
the level is not the median. -/
theorem paired (k a b y : ℝ) :
    loss k a y - loss k b y = k*(b-a)+40*(max (a-y) 0 - max (b-y) 0) := by
  unfold loss
  ring

def jump (q l : ℝ) : ℝ := if q ≤ l then 40 else 0

theorem affine {q l r y : ℝ} (k : ℝ) (h : q ≤ l ∨ r ≤ q)
    (hl : l ≤ y) (hr : y ≤ r) :
    loss k q y - loss k q l = (k-40+jump q l)*(y-l) := by
  unfold loss jump
  split
  · rename_i hd
    rw [max_eq_right (sub_nonpos.mpr (hd.trans hl)),max_eq_right (sub_nonpos.mpr hd)]
    ring
  · rename_i hd
    have hi := h.resolve_left hd
    rw [max_eq_left (sub_nonneg.mpr (hr.trans hi)),max_eq_left (sub_nonneg.mpr ((hl.trans hr).trans hi))]
    ring

variable {I : Type} [Fintype I]

def gain (k a b : I → ℝ) (y : ℝ) :=
  ∑ i, (loss (k i) (a i) y - loss (k i) (b i) y)

def slope (a b : I → ℝ) (l : ℝ) :=
  ∑ i, (jump (a i) l - jump (b i) l)

theorem sweep (k a b : I → ℝ) {l r y : ℝ}
    (ha : ∀ i, a i ≤ l ∨ r ≤ a i) (hb : ∀ i, b i ≤ l ∨ r ≤ b i)
    (hl : l ≤ y) (hr : y ≤ r) :
    gain k a b y - gain k a b l = slope a b l * (y-l) := by
  unfold gain slope
  rw [← sum_sub_distrib,sum_mul]
  apply sum_congr rfl
  intro i _
  linarith [affine (k i) (ha i) hl hr,affine (k i) (hb i) hl hr]

/-- C is any finite set containing both endpoints and all interior
quantiles. A and B are tested on C, not on separate latent readings. -/
theorem knots (k a b : I → ℝ) (C : Finset ℝ) {L U A B : ℝ}
    (cL : L ∈ C) (cU : U ∈ C) (inC : ∀ t ∈ C, L ≤ t ∧ t ≤ U)
    (ca : ∀ i, L ≤ a i → a i ≤ U → a i ∈ C)
    (cb : ∀ i, L ≤ b i → b i ≤ U → b i ∈ C)
    (ok : ∀ t ∈ C, A ≤ gain k a b t ∧ gain k a b t ≤ B)
    (y : ℝ) (hy : L ≤ y) (hz : y ≤ U) :
    A ≤ gain k a b y ∧ gain k a b y ≤ B := by
  let P := C.filter (fun t => t ≤ y)
  let Q := C.filter (fun t => y ≤ t)
  have hp : P.Nonempty := ⟨L,mem_filter.mpr ⟨cL,hy⟩⟩
  have hq : Q.Nonempty := ⟨U,mem_filter.mpr ⟨cU,hz⟩⟩
  let l := P.max' hp
  let r := Q.min' hq
  have pl : l ∈ C ∧ l ≤ y := mem_filter.mp (P.max'_mem hp)
  have qr : r ∈ C ∧ y ≤ r := mem_filter.mp (Q.min'_mem hq)
  have side (v : ℝ) (h : L ≤ v → v ≤ U → v ∈ C) : v ≤ l ∨ r ≤ v := by
    by_contra! bad
    have cv := h ((inC l pl.1).1.trans bad.1.le) (bad.2.le.trans (inC r qr.1).2)
    rcases le_total v y with h₁ | h₂
    · exact bad.1.not_ge (P.le_max' v (mem_filter.mpr ⟨cv,h₁⟩))
    · exact bad.2.not_ge (Q.min'_le v (mem_filter.mpr ⟨cv,h₂⟩))
  have hs (t : ℝ) := sweep k a b (l := l) (r := r) (y := t)
    (fun i => side _ (ca i)) (fun i => side _ (cb i))
  have ey := hs y pl.2 qr.2
  have er := hs r (pl.2.trans qr.2) le_rfl
  have left := ok _ pl.1
  have right := ok _ qr.1
  rcases le_total 0 (slope a b l) with pos|neg
  · constructor
    · nlinarith [mul_nonneg pos (sub_nonneg.mpr pl.2)]
    · nlinarith [mul_nonneg pos (sub_nonneg.mpr qr.2)]
  · constructor
    · nlinarith [mul_nonpos_of_nonpos_of_nonneg neg (sub_nonneg.mpr qr.2)]
    · nlinarith [mul_nonpos_of_nonpos_of_nonneg neg (sub_nonneg.mpr pl.2)]

def point (a b y : ℝ) := |a-y| - |b-y|

/-- Two opposite adjustments cancel whenever they target the same sensor. -/
theorem opposite (a b y : ℝ) : point a b y + point b a y = 0 := by
  unfold point
  ring

/-- Treating the same sensor as three independent outcomes can manufacture
a reversal. Every physically shared y in the interval yields +0.1 total.
Choosing the worst compatible y separately yields -1.9. -/
theorem thermometer :
    (∀ y : ℝ, 19.5 ≤ y → y ≤ 20.5 →
      point 19 21 y + point 21 19 y + point 22 21.9 y = 0.1) ∧
    point 19 21 19.5 + point 21 19 20.5 + point 22 21.9 20 = -1.9 := by
  constructor
  · intro y _ hy
    rw [opposite]
    unfold point
    rw [abs_of_nonneg (by linarith : 0 ≤ 22-y),abs_of_nonneg (by linarith : 0 ≤ 21.9-y)]
    ring
  · norm_num [point,abs_eq_max_neg]

end
end QuantileAudit
