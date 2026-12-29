import Draft.EvidenceLimits
open Lean in
run_cmd do
  let env ← getEnv
  let mut used : NameSet := {}
  let mut n : Nat := 0
  for m in [`Draft.Evidence, `Draft.Exact, `Draft.EvidenceLimits] do
    let some i := env.getModuleIdx? m | throwError "{m} is not loaded"
    for c in env.header.moduleData[i.toNat]!.constNames do
      n := n + 1
      for a in ← collectAxioms c do used := used.insert a
  logInfo m!"{toString n} constants of the three modules use only: {toString used.toList}"
