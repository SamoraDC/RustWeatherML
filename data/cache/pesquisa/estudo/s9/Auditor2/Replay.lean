import Lean
import Lean.Replay
/-! Auditor: every declaration of the finished modules goes through the Lean kernel again, on top of their imports only (what `leanchecker` does),
so that nothing done by tactics, by the elaborator or by my own compilation is trusted. Then the axioms are collected by walking the whole dependency
graph down through Mathlib, without the precomputed lists that `#print axioms` reads from the compiled files. -/
open Lean

def here : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s9/Auditor2"

/-- All axioms reachable from `roots`, and the number of constants visited. -/
partial def axiomsOf (find : Name → Option ConstantInfo) (roots : Array Name) : Array Name × Nat := Id.run do
  let mut seen : NameHashSet := {}
  let mut todo := roots
  let mut out := #[]
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    let some i := find c | continue
    if i matches .axiomInfo _ then out := out.push c
    todo := todo ++ i.type.getUsedConstants
    if let some v := i.value? (allowOpaque := true) then todo := todo ++ v.getUsedConstants
    if let .inductInfo v := i then todo := todo ++ v.ctors.toArray
  return (out, seen.size)

def main' (m : String) : IO Unit := do
  let sp ← searchPathRef.get
  searchPathRef.set ((here / "final") :: sp)
  let (data, _) ← readModuleData (here / "final/Formal" / (m ++ ".olean"))
  let env ← importModules data.imports {} 0
  let mut new : Std.HashMap Name ConstantInfo := {}
  for c in data.constants do new := new.insert c.name c
  let out ← env.toKernelEnv.replay new
  let ok := data.constants.all fun c => (out.find? c.name).any fun d => d.type == c.type
  IO.println s!"{m}: {data.constants.size} declarations re-checked by the kernel, all present afterwards with the same type: {ok}"
  let thms := data.constants.filter fun c => (c matches .thmInfo _) && !c.name.isInternalDetail
  let (a, k) := axiomsOf out.find? (data.constants.map (·.name))
  IO.println s!"{m}: axioms behind all constants of the module together: {a} ({k} constants visited)"
  for t in thms do
    let (a, k) := axiomsOf out.find? #[t.name]
    IO.println s!"  {t.name}: {a.qsort Name.lt} ({k} constants visited)"
  searchPathRef.set sp

#eval main' "Evidence"
#eval main' "Exact"
