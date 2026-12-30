import Lean
/-! Every constant of the modules as they were audited (compiled by the second auditor) must exist in the drafts with the same type, and definitions
with the same value. Only the compiled files are read. -/
open Lean
def old : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s9/Auditor2/final/Formal"
def new : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work/lib/Draft"
def checkModule (m : String) : IO Unit := do
  let (a, _) ← readModuleData (old / (m ++ ".olean"))
  let (b, _) ← readModuleData (new / (m ++ ".olean"))
  let mut there : Std.HashMap Name ConstantInfo := {}
  for c in b.constants do there := there.insert c.name c
  let names := a.constants.filter fun c => !c.name.isInternalDetail
  let mut same := 0
  for c in names do
    match there[c.name]? with
    | none => IO.println s!"{m}: MISSING {c.name}"
    | some d =>
      if c.type != d.type then IO.println s!"{m}: TYPE CHANGED {c.name}"
      else if (c matches .defnInfo _) && c.value? != d.value? then IO.println s!"{m}: VALUE CHANGED {c.name}"
      else same := same + 1
  let added := b.constants.filter fun c => !c.name.isInternalDetail && !(a.constants.any (·.name == c.name))
  IO.println s!"{m}: {names.size} old constants, {same} unchanged; added: {added.map (·.name)}"
#eval checkModule "Evidence"
#eval checkModule "Exact"
