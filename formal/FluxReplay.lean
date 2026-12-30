import Formal.FluxExact

/-! A deterministic interface for tests/flux_reference.rs. The sum of the
two half-profiles is zero. The worst amplitude for one is 255/1024. -/
open FluxExact

def profile (r : ℕ) (k : Fin 3) (j : ℕ) : ℚ :=
  let magnitude : ℚ := ((61*r + 47*k.val + 17*(j%10) + 13*(j%10)^2) % 256 : ℕ)
  if j < 10 then magnitude / 1024 else -magnitude / 1024

def feature (r : ℕ) (k : Fin 3) : ℚ :=
  (((7*r + 23*k.val + 3*r*k.val) % 129 : ℕ) : ℚ) / 64 - 1

def main : IO Unit := do
  for r in [0:16] do
    let d := ratio (profile r) (feature r)
    for q in [0:81] do
      let u := (q : ℚ) / 80
      let v := rank 20 d u
      IO.println s!"{r} {q} {v.num} {v.den}"
