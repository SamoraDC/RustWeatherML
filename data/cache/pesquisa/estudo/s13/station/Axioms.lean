import Formal.Apprentice
import Formal.Optimality
import Formal.Aggregation
import Formal.Coverage
/-! Which axioms does every constant of the four modules use? -/
open Lean

run_cmd do
  let env ← getEnv
  for m in [`Formal.Apprentice, `Formal.Optimality, `Formal.Aggregation, `Formal.Coverage] do
    let some idx := env.getModuleIdx? m | logError s!"{m} not loaded"
    let names := env.constants.fold (init := #[]) fun acc n _ => if env.getModuleIdxFor? n == some idx then acc.push n else acc
    let mut used : NameSet := {}
    let mut count : Nat := 0
    for n in names do
      count := count + 1
      for a in ← Elab.Command.liftCoreM (collectAxioms n) do used := used.insert a
    logInfo m!"{m}: {count} constants, axioms used: {used.toList}"
