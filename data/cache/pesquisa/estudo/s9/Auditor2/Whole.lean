import Lean
/-! Auditor: the six finished modules imported together (what `Formal.lean` should do), and the axioms behind all of them. -/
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

#eval show IO Unit from do
  let sp ← searchPathRef.get
  searchPathRef.set ((here / "final") :: sp)
  let mods : Array Name := #[`Formal.Apprentice, `Formal.Optimality, `Formal.Aggregation, `Formal.Coverage, `Formal.Evidence, `Formal.Exact]
  let env ← importModules (mods.map fun m => { module := m }) {} 0
  let mut roots : Array Name := #[]
  for m in mods do
    let some i := env.getModuleIdx? m | IO.println s!"missing {m}"
    let names := env.header.moduleData[i.toNat]!.constNames
    let bad := names.filter fun n => (env.find? n).any fun c => c.type.getUsedConstants.contains ``sorryAx || (c.value? (allowOpaque := true)).any (·.getUsedConstants.contains ``sorryAx)
    let thms := names.filter fun n => !n.isInternalDetail && (env.find? n).any (· matches .thmInfo _)
    IO.println s!"{m}: {names.size} constants, {thms.size} theorems, constants with sorry: {bad}"
    roots := roots ++ names
  let (a, k) := axiomsOf (env.find? ·) roots
  IO.println s!"six modules together: axioms {a} ({k} constants visited)"
