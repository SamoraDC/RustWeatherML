import Formal.Exact

/-!
Reads questions from the standard input and answers them with the exact programs of `Formal/Exact.lean`.
Run with `lake env lean --run Reference.lean`. Numbers are integers or fractions such as `-3/8`.

* `solve p γ days`, then for each day the number of hours, then for each hour `weight resid dir₁ … dirₚ`:
  prints the coefficients of the station, or `none`.
* `gain c days`, then for each day the number of cases, then for each case `old new obs` in hundredths of a degree:
  prints the total gain and the guaranteed total gain, in units of `c`.
-/

open Exact

/-- Reads the tokens one by one. -/
abbrev Reader := StateT (List String) (Except String)

def word : Reader String := do
  match ← get with
  | [] => throw "unexpected end of input"
  | w :: rest => set rest; return w

def int : Reader Int := do
  let w ← word
  match w.toInt? with
  | some i => return i
  | none => throw s!"not an integer: {w}"

def nat : Reader Nat := return (← int).toNat

def rat : Reader Rat := do
  let w ← word
  match w.splitOn "/" with
  | [a] => match a.toInt? with
    | some i => return i
    | none => throw s!"not a number: {w}"
  | [a, b] => match a.toInt?, b.toNat? with
    | some i, some n => return mkRat i n
    | _, _ => throw s!"not a number: {w}"
  | _ => throw s!"not a number: {w}"

def times {α : Type} (n : Nat) (r : Reader α) : Reader (List α) := (List.range n).mapM fun _ => r

def vector (p : Nat) : Reader (Vector Rat p) := do
  let a := (← times p rat).toArray
  return Vector.ofFn fun i => a[(i : Nat)]!

def hour (p : Nat) : Reader (ObsQ p) := do
  let weight ← rat
  let resid ← rat
  return ⟨← vector p, weight, resid⟩

def answer : Reader String := do
  match ← word with
  | "solve" =>
    let p ← nat
    let γ ← rat
    let days ← times (← nat) (do times (← nat) (hour p))
    match solve (runQ γ days) with
    | some d => return " ".intercalate (d.toList.map fun q => s!"{q.num}/{q.den}")
    | none => return "none"
  | "gain" =>
    let c ← rat
    let days ← times (← nat) (do times (← nat) (do return (⟨← int, ← int, ← int⟩ : CaseZ)))
    let total := (days.map (gainQ c)).sum
    let sure := certifiedGain c days
    return s!"{total.num}/{total.den} {sure.num}/{sure.den}"
  | w => throw s!"unknown question: {w}"

partial def answers : Reader (List String) := do
  if (← get).isEmpty then return [] else return (← answer) :: (← answers)

def main : IO UInt32 := do
  let text ← (← IO.getStdin).readToEnd
  match answers.run (text.split Char.isWhitespace |>.toList.map (·.toString) |>.filter (· ≠ "")) with
  | .ok (lines, _) => lines.forM IO.println; return 0
  | .error e => IO.eprintln e; return 1
