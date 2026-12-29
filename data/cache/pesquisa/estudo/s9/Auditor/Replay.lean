import Lean
import Lean.Replay
/-! Auditor: send every declaration of the four built modules to the Lean kernel again, on top of their imports only
(the same thing `leanchecker` does), so that nothing done by tactics or by the elaborator is trusted. -/
open Lean

#eval show IO Unit from do
  for m in ["Coverage", "Aggregation", "Apprentice", "Optimality"] do
    let file : System.FilePath := "/home/samoradc/SamoraDC/RustWeatherML/formal/.lake/build/lib/lean/Formal" / (m ++ ".olean")
    let (data, _) ← readModuleData file
    let env ← importModules data.imports {} 0
    let mut new : Std.HashMap Name ConstantInfo := {}
    for c in data.constants do new := new.insert c.name c
    let out ← env.toKernelEnv.replay new
    let ok := data.constants.all fun c => (out.find? c.name).any fun d => d.type == c.type
    IO.println s!"{m}: {data.constants.size} declarations re-checked by the kernel, all present afterwards with the same type: {ok}; imports: {data.imports.map (·.module)}"
