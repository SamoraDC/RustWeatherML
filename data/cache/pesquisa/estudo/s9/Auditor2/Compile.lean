import Lean
/-! Auditor: compiles the frozen originals and the finished files into two separate folders of the scratch area, with the same
option the project uses (`autoImplicit = false`). Nothing in the project is written. -/
open Lean

def root : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML"
def here : System.FilePath := root / "data/cache/pesquisa/estudo/s9/Auditor2"

unsafe def compile (label : String) (src : System.FilePath) : IO Unit := do
  let sp ← searchPathRef.get
  searchPathRef.set ((here / label) :: sp)
  for m in ["Evidence", "Exact"] do
    let file := src / (m ++ ".lean")
    let text ← IO.FS.readFile file
    enableInitializersExecution
    let env? ← Elab.runFrontend text (({} : Options).insert `autoImplicit (.ofBool false)) s!"{label}/{m}.lean" (`Formal ++ m.toName)
      (oleanFileName? := some (here / label / "Formal" / (m ++ ".olean")))
    IO.println s!"{label} {m}: {if env?.isSome then "compiled" else "FAILED"}"
  searchPathRef.set sp

#eval show IO Unit from unsafe do
  compile "original" (root / "data/cache/pesquisa/estudo/s9/enunciados2")
  compile "final" (root / "formal/Formal")
