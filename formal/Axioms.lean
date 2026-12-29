import Formal
import Lean.Util.CollectAxioms

/-! Inspect all declarations belonging to the project's imported modules, including
auxiliary and private proofs. Fail if a local axiom exists or any theorem uses an
unapproved assumption (including sorryAx, native code or an untrusted oracle).
This is an audit of theorem dependencies, not of the correspondence with Rust. -/

open Lean Elab Command

run_cmd do
  let env ← getEnv
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let mut count : Nat := 0
  let mut modules : Nat := 0
  for i in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[i]!
    if modName == `Formal || !(`Formal).isPrefixOf modName then continue
    modules := modules + 1
    let mut checked : Nat := 0
    for info in env.header.moduleData[i]!.constants do
      match info with
      | .axiomInfo _ => throwError "local axiom in {modName}: {info.name}"
      | .thmInfo _ =>
        let deps ← collectAxioms info.name
        for a in deps do
          unless allowed.contains a do
            throwError "{info.name} in {modName} uses {a}"
        checked := checked + 1
      | _ => pure ()
    count := count + checked
    logInfo m!"{modName} checked {checked}"
  if modules == 0 || count == 0 then throwError "no local modules or theorems audited"
  logInfo m!"Axiom audit passed for {count} theorem declarations in {modules} modules"
