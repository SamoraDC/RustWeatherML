import Formal
/-! Auditor: the statements as Lean understood them, with all parentheses, to rule out precedence surprises. -/
set_option pp.parens true
set_option pp.fieldNotation false
set_option linter.unusedVariables false
open MasterApprentice
#print Coverage.miss
#print Coverage.size
#check @Coverage.size.eq_2
#check @Coverage.size_mem
#check @Coverage.coverage
#check @Coverage.coverage_delayed
#print Aggregation.total
#print Aggregation.weight
#print Aggregation.blend
#print Aggregation.spread
#check @Aggregation.blend_regret
#check @Aggregation.blend_mean_regret
#check @Aggregation.average_le
#print Memory.learn
#print Memory.fade
#print Memory.day
#print Memory.run
#print Memory.coef
#print Memory.share
#print Memory.forecast
#print gram
#print rhs
#print NonnegWeights
#print loss
#print issue
#check @run_eq_batch
#check @coef_unique_minimiser
#check @certificate
#check @causal
#print World.resid
#print World.truth
#print World.mse
#print World.hours
#print World.memory
#print World.best
#check @World.mse_eq
#check @World.apprentice_eq_best
#check @World.best_is_optimal
#check @World.stated_uncertainty_is_true
#check @World.le_global_model
#check @World.le_old_filter
#check @world_exists
