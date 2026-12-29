import Draft.Exact

/-!
Reads questions from the standard input and answers them with the exact programs of `Formal/Exact.lean`.
Run with `lake env lean --run Reference.lean`. Numbers are integers or fractions such as `-3/8`.

* `solve p γ days`, then for each day the number of hours, then for each hour `weight resid dir₁ … dirₚ`:
  prints the coefficients of the station, or `none`.
* `gain c days`, then for each day the number of cases, then for each case `old new obs` in hundredths of a degree:
  prints the total score and the lower bound `certifiedGain`. One unit is `c` hundredths of a degree, or the mean
  disagreement on a day when that is more than `c`.
* `issued d c days`, then the same as for `gain`: the forecasts were issued up to `d` days before the day they are judged
  on (`d` from 0 to 3). Prints the total score, the lower bound `certifiedGainIssued` and the number of days when the
  mean disagreement is more than `c`.

The theorems need `c` above 0, and weights and a forgetting factor that are not negative. Any other input, or a zero
denominator, is refused: the program prints what is wrong, gives no answer at all and ends with exit code 1.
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

def nat : Reader Nat := do
  let i ← int
  if i < 0 then throw s!"negative count: {i}" else return i.toNat

def rat : Reader Rat := do
  let w ← word
  match w.splitOn "/" with
  | [a] => match a.toInt? with
    | some i => return i
    | none => throw s!"not a number: {w}"
  | [a, b] => match a.toInt?, b.toNat? with
    | some _, some 0 => throw s!"zero denominator: {w}"
    | some i, some n => return mkRat i n
    | _, _ => throw s!"not a number: {w}"
  | _ => throw s!"not a number: {w}"

def times {α : Type} (n : Nat) (r : Reader α) : Reader (List α) := (List.range n).mapM fun _ => r

def vector (p : Nat) : Reader (Vector Rat p) := do
  let a := (← times p rat).toArray
  return Vector.ofFn fun i => a[(i : Nat)]!

def hour (p : Nat) : Reader (ObsQ p) := do
  let weight ← rat
  if weight < 0 then throw s!"negative weight: {weight}"
  let resid ← rat
  return ⟨← vector p, weight, resid⟩

/-- `c` and the cases of every day. -/
def scoreboard : Reader (Rat × List (List CaseZ)) := do
  let c ← rat
  if c ≤ 0 then throw s!"c must be above 0: {c}"
  return (c, ← times (← nat) (do times (← nat) (do return ⟨← int, ← int, ← int⟩)))

def fraction (q : Rat) : String := s!"{q.num}/{q.den}"

def answer : Reader String := do
  match ← word with
  | "solve" =>
    let p ← nat
    let γ ← rat
    if γ < 0 then throw s!"negative forgetting factor: {γ}"
    let days ← times (← nat) (do times (← nat) (hour p))
    match solve (runQ γ days) with
    | some d => return " ".intercalate (d.toList.map fraction)
    | none => return "none"
  | "gain" =>
    let (c, days) ← scoreboard
    return s!"{fraction (days.map (gainQ c)).sum} {fraction (certifiedGain c days)}"
  | "issued" =>
    let d ← nat
    let (c, days) ← scoreboard
    if h : d < 4 then
      let sure := certifiedGainIssued ⟨d, h⟩ c days
      return s!"{fraction (days.map (gainQ c)).sum} {fraction sure} {daysAbove c days}"
    else throw s!"forecasts issued more than 3 days before are not covered: {d}"
  | w => throw s!"unknown question: {w}"

partial def answers : Reader (List String) := do
  if (← get).isEmpty then return [] else return (← answer) :: (← answers)

/-- The answers to all the questions of a text, or the first thing that is wrong with it. -/
def reply (text : String) : Except String (List String) :=
  (·.1) <$> answers.run (text.split Char.isWhitespace |>.toList.map (·.toString) |>.filter (· ≠ ""))

def mainCopy : IO UInt32 := do
  match reply (← (← IO.getStdin).readToEnd) with
  | .ok lines => lines.forM IO.println; return 0
  | .error e => IO.eprintln e; return 1

/-! Lean checks these examples each time the file is run, before it reads any question. -/

#guard (reply "solve 2 99/100 3 2 2 3/10 1 1/2 1/2 -7/10 -1/3 2 1 1/2 -7/10 -1/3 2 2 2 3/10 1 1/2 2 3/10 1 1/2").toOption =
  some ["56410302249/160245717410 -16234927026/80122858705"]
#guard (reply "gain 50 1 1 0 10 10").toOption = some ["1/5 -11358304247/1953125000"]
#guard (reply "issued 3 50 1 1 0 10 10").toOption = some ["1/5 -68116116747/1953125000 0"]
#guard ["solve 1 1/0 0", "solve 1 -1/2 0", "solve 1 1/2 1 1 -1 1 1", "gain 0 0", "issued 4 50 0"].all fun wrong =>
  (reply wrong).toOption.isNone

#eval show IO Unit from do
  for line in (← IO.FS.lines "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work/cases.txt") do
    match reply line with
    | .ok lines => IO.println s!"= {"|".intercalate lines}"
    | .error e => IO.println s!"= ERROR {e}"
