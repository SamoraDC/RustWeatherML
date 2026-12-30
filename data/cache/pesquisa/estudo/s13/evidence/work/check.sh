#!/bin/bash
# check.sh Name ... : type-checks the draft Name.lean against the other drafts (module names Draft.*) and saves its olean in lib/.
# The project folder is only read. autoImplicit is off, as in the lakefile.
here=/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work; r=0
for m in "$@"; do
  python3 -I - "$here" "$m" <<'P'
import re,sys
here,m=sys.argv[1:]
t=open(f'{here}/{m}.lean',encoding='utf-8').read()
t=re.sub(r'^import Formal\.(Evidence|Exact|EvidenceLimits)$',r'import Draft.\1',t,flags=re.M)
L=t.split('\n'); k=max(i for i,l in enumerate(L) if l.startswith('import '))
L.insert(k+1,'set_option autoImplicit false')
t='\n'.join(L)+f'''
run_cmd do
  let env ← Lean.getEnv
  if (← Lean.MonadLog.hasErrors) then throwError "not saved"
  Lean.writeModule (env.setMainModule `Draft.{m}) "{here}/lib/Draft/{m}.olean"
'''
open(f'{here}/gen/{m}.lean','w',encoding='utf-8').write(t)
P
  s=$(date +%s); LEAN_PATH=$here/lib $here/../../../../codigo/prova $here/gen/$m.lean; e=$?; [ $e -ne 0 ] && r=1; echo "$m: exit $e in $(( $(date +%s)-s )) s"
done; exit $r
