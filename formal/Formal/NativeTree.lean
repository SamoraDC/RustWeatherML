import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Range
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! # Greedy tree construction and conservative uncertainty on inputs
The statements about a gain concern the regularized local quadratic, on
the rows sampled by one tree. They do not compare any future observations.
-/
namespace NativeTree
open Finset
noncomputable section

/-- Count right-inclusive cutpoints. Stored cuts have zero-based indices.
The comparison in the binned learner uses a one-based split. -/
def rank (c : ℕ → ℝ) (n : ℕ) (x : ℝ) :=
  ((range n).filter fun j => c j ≤ x).card

theorem rank_lt {c : ℕ → ℝ} {k n : ℕ} (idx : k < n)
    (sorted : ∀ i j : ℕ, i ≤ j → j < n → c i ≤ c j) (x : ℝ) :
    rank c n x < k+1 ↔ x < c k := by
  constructor
  · intro h
    apply lt_of_not_ge
    intro bad
    have sub : range (k+1) ⊆ (range n).filter fun j => c j ≤ x := by
      intro j hj
      have jle : j ≤ k := Nat.le_of_lt_succ (mem_range.mp hj)
      exact mem_filter.mpr ⟨mem_range.mpr (jle.trans_lt idx), (sorted j k jle idx).trans bad⟩
    have le := card_le_card sub
    rw [card_range] at le
    exact (not_lt.mpr le) h
  · intro h
    have sub : (range n).filter (fun j => c j ≤ x) ⊆ range k := by
      intro j hj
      obtain ⟨hn,hx⟩ := mem_filter.mp hj
      apply mem_range.mpr
      exact lt_of_not_ge fun kj => (not_lt.mpr ((sorted k j kj (mem_range.mp hn)).trans hx)) h
    have le := card_le_card sub
    rw [card_range] at le
    exact Nat.lt_succ_of_le le

/-- In training the first cut is the minimum, so bin zero is reserved for
missing. This is *not* true for a new value below the training minimum. -/
theorem selected_nonzero {c : ℕ → ℝ} {n : ℕ} {x : ℝ}
    (haveCut : 0 < n) (selected : c 0 ≤ x) : 0 < rank c n x :=
  card_pos.mpr ⟨0,mem_filter.mpr ⟨mem_range.mpr haveCut,selected⟩⟩

theorem new_minimum (c : ℕ → ℝ) (n : ℕ) (x : ℝ)
    (h : ∀ j < n, x < c j) : rank c n x = 0 := by
  unfold rank
  rw [card_eq_zero,filter_eq_empty_iff]
  exact fun j hj => (h j (mem_range.mp hj)).not_ge

/-- Twice the fall in the leaf surrogate at displacement z. -/
def benefit (g q z : ℝ) := 2*g*z-q*z^2
def worth (g q : ℝ) := g*(g/q)
theorem square (g q z : ℝ) (hq : 0 < q) :
    worth g q - benefit g q z = q*(z-g/q)^2 := by
  unfold worth benefit
  field_simp
  ring

theorem best_step (g q z : ℝ) (hq : 0 < q) :
    benefit g q z ≤ worth g q := by
  exact sub_nonneg.mp (by rw [square g q z hq]; positivity)

theorem shrink (g q r : ℝ) (hq : 0 < q) :
    benefit g q (r*(g/q)) = r*(2-r)*worth g q := by
  unfold benefit worth
  field_simp

/-- One common learning rate preserves sign of the split's surrogate gain. -/
theorem split_ok (g q g₁ q₁ g₂ q₂ r : ℝ) (hq : 0 < q) (h₁ : 0 < q₁)
    (h₂ : 0 < q₂) (lo : 0 < r) (hi : r ≤ 1)
    (better : worth g q < worth g₁ q₁ + worth g₂ q₂) :
    benefit g q (r*(g/q)) <
      benefit g₁ q₁ (r*(g₁/q₁)) + benefit g₂ q₂ (r*(g₂/q₂)) := by
  rw [shrink _ _ _ hq,shrink _ _ _ h₁,shrink _ _ _ h₂,← mul_add]
  exact mul_lt_mul_of_pos_left better (mul_pos lo (by linarith))

/-- Conservatively branch both ways whenever the input uncertainty straddles
the numerical split. Equality goes right. Missingness is handled separately. -/
def fixed (l h cut : ℝ) : Option Bool :=
  if h < cut then some true else if cut ≤ l then some false else none

theorem fixed_sound {l h x : ℝ} (lo : l ≤ x) (hi : x ≤ h) (cut : ℝ) (b : Bool)
    (f : fixed l h cut = some b) : decide (x < cut) = b := by
  unfold fixed at f
  split at f
  · rename_i v
    cases f
    simp [hi.trans_lt v]
  · split at f
    · rename_i v
      cases f
      simp [not_lt.mpr (v.trans lo)]
    · contradiction

/-- A tree is an immutable hierarchy. The index type identifies split tests including
their handling of missing values. Array decoding and reachability are checked by Rust. -/
inductive Tree (A : Type*) where
  | leaf (value : ℝ)
  | fork (test : A) (l r : Tree A)

variable {A : Type*}
def evaluate (choose : A → Bool) : Tree A → ℝ
  | .leaf v => v
  | .fork a l r => if choose a then evaluate choose l else evaluate choose r

def box (known : A → Option Bool) : Tree A → ℝ × ℝ
  | .leaf v => (v,v)
  | .fork a l r =>
      let u := box known l
      let v := box known r
      match known a with
      | some true => u
      | some false => v
      | none => (min u.1 v.1, max u.2 v.2)

theorem enclosed (known : A → Option Bool) (choose : A → Bool)
    (ok : ∀ a b, known a = some b → choose a = b) (t : Tree A) :
    (box known t).1 ≤ evaluate choose t ∧ evaluate choose t ≤ (box known t).2 := by
  induction t with
  | leaf v => simp [box,evaluate]
  | fork a l r hl hr =>
    cases eq : known a with
    | some b =>
      have c := ok a b eq
      cases b
      · simpa [box,evaluate,eq,c] using hr
      · simpa [box,evaluate,eq,c] using hl
    | none =>
      cases c : choose a
      · simpa [box,evaluate,eq,c] using
          And.intro ((min_le_right (box known l).1 _).trans hr.1)
            (hr.2.trans (le_max_right (box known l).2 _))
      · simpa [box,evaluate,eq,c] using
          And.intro ((min_le_left _ (box known r).1).trans hl.1)
            (hl.2.trans (le_max_left _ (box known r).2))

theorem forest {I : Type*} [Fintype I] (known : A → Option Bool) (choose : A → Bool)
    (ok : ∀ a b, known a = some b → choose a = b) (trees : I → Tree A) (base : ℝ) :
    base + ∑ i, (box known (trees i)).1 ≤ base + ∑ i, evaluate choose (trees i) ∧
    base + ∑ i, evaluate choose (trees i) ≤ base + ∑ i, (box known (trees i)).2 := by
  exact ⟨add_le_add le_rfl (sum_le_sum (fun i _ => (enclosed known choose ok (trees i)).1)),
         add_le_add le_rfl (sum_le_sum (fun i _ => (enclosed known choose ok (trees i)).2))⟩

end
end NativeTree
