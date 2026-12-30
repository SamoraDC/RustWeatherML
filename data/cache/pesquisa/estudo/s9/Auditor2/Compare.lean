import Lean
/-! Auditor: exact comparison, at kernel level, of every constant of the two original modules with the constant of the same name in the
finished modules (types always; values too, except for theorems). -/
open Lean

def here : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s9/Auditor2"
def built : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML/formal/.lake/build/lib/lean/Formal"

def kind : ConstantInfo → String
  | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "theorem" | .opaqueInfo _ => "opaque" | .quotInfo _ => "quot"
  | .inductInfo _ => "inductive" | .ctorInfo _ => "constructor" | .recInfo _ => "recursor"

def usesSorry (c : ConstantInfo) : Bool :=
  c.type.getUsedConstants.contains ``sorryAx || (c.value? (allowOpaque := true)).any (·.getUsedConstants.contains ``sorryAx)

def compare (label : String) (old new : System.FilePath) : IO Unit := do
  let (o, _) ← readModuleData old
  let (n, _) ← readModuleData new
  let mut nm : Std.HashMap Name ConstantInfo := {}
  for c in n.constants do nm := nm.insert c.name c
  let mut on : Std.HashSet Name := {}
  for c in o.constants do on := on.insert c.name
  IO.println s!"================ {label}: {o.constants.size} old constants, {n.constants.size} new constants"
  IO.println s!"imports old {o.imports.map (·.module)}\nimports new {n.imports.map (·.module)}"
  let mut same := 0
  let mut bad := 0
  for c in o.constants do
    match nm[c.name]? with
    | none => bad := bad + 1; IO.println s!"MISSING in the new file: {c.name} ({kind c})"
    | some c' =>
      let typeOk := c.type == c'.type && c.levelParams == c'.levelParams && kind c == kind c'
      let valueOk := match c, c' with
        | .thmInfo _, .thmInfo _ => true
        | .inductInfo a, .inductInfo b => a.ctors == b.ctors && a.numParams == b.numParams && a.numIndices == b.numIndices && a.all == b.all && a.isUnsafe == b.isUnsafe
        | .ctorInfo a, .ctorInfo b => a == b
        | .recInfo a, .recInfo b => a == b
        | a, b => a.value? (allowOpaque := true) == b.value? (allowOpaque := true) && a.isUnsafe == b.isUnsafe
      if typeOk && valueOk then same := same + 1
      else bad := bad + 1; IO.println s!"DIFFERENT: {c.name} ({kind c}) type equal: {typeOk}, value equal: {valueOk}"
  IO.println s!"identical: {same}, different or missing: {bad}"
  IO.println s!"axioms declared in the new module: {(n.constants.filter (kind · == "axiom")).map (·.name)}"
  IO.println s!"unsafe, partial or opaque in the new module: {(n.constants.filter fun c => c.isUnsafe || c.isPartial || kind c == "opaque").map (·.name)}"
  IO.println s!"constants of the new module that mention sorryAx: {(n.constants.filter usesSorry).map (·.name)}"
  IO.println s!"constants of the OLD module that mention sorryAx: {(o.constants.filter usesSorry).map (·.name)}"
  IO.println s!"theorems of the old module: {(o.constants.filter fun c => kind c == "theorem" && !c.name.isInternalDetail).map (·.name)}"
  IO.println s!"new constants that did not exist before: {((n.constants.filter fun c => !on.contains c.name && !c.name.isInternalDetail).map fun c => s!"{c.name} ({kind c})")}"

#eval compare "Evidence (frozen original compiled by me -> finished)" (here / "original/Formal/Evidence.olean") (here / "final/Formal/Evidence.olean")
#eval compare "Exact (frozen original compiled by me -> finished)" (here / "original/Formal/Exact.olean") (here / "final/Formal/Exact.olean")
#eval compare "control: Evidence (stale module in the project build folder, compiled 09:26 -> frozen original compiled by me)" (built / "Evidence.olean") (here / "original/Formal/Evidence.olean")
