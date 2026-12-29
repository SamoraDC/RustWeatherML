import Formal.Flux
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.Rat.BigOperators

/-! Rational, executable evaluation of the *rank* part of the distribution.
This theorem identifies the computation with the real-valued definition.
The logistic transformation and the floating point implementation have their
own numerical checks. -/
namespace FluxExact
open Finset

def ratio {k : ℕ} (a : Fin k → ℕ → ℚ) (x : Fin k → ℚ) (j : ℕ) :=
  1 + ∑ i, x i * a i j

def rank (n : ℕ) (d : ℕ → ℚ) (u : ℚ) :=
  ∑ j ∈ range n, d j * (min u (((j+1 : ℕ) : ℚ) / n) - min u ((j:ℚ) / n))

theorem ratio_real {k : ℕ} (a : Fin k → ℕ → ℚ) (x : Fin k → ℚ) (j : ℕ) :
    (ratio a x j : ℝ) = Flux.ratio (fun i l => (a i l : ℝ)) (fun i => (x i : ℝ)) j := by
  simp [ratio, Flux.ratio]

theorem rank_real (n : ℕ) (d : ℕ → ℚ) (u : ℚ) :
    (rank n d u : ℝ) = Flux.cdf n (fun j => (d j : ℝ)) (u : ℝ) := by
  simp [rank, Flux.cdf, Flux.used, Flux.piece, Flux.cut]

theorem evaluation {k : ℕ} (a : Fin k → ℕ → ℚ) (x : Fin k → ℚ) (n : ℕ) (u : ℚ) :
    (rank n (ratio a x) u : ℝ) =
      Flux.cdf n (Flux.ratio (fun i l => (a i l : ℝ)) (fun i => (x i : ℝ))) u := by
  rw [rank_real]
  simp only [ratio_real]

end FluxExact
