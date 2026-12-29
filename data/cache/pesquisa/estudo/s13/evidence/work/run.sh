#!/bin/bash
# run.sh [Name] < questions : runs the draft Name.lean (default Reference) with its real main, inside the same thermal brake and lean slot as `prova`.
here=/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work; m=${1:-Reference}
source ~/.elan/env; v=$here/../../../.vagas; mkdir -p $here/gen
sed -E 's/^import Formal\.(Evidence|Exact|EvidenceLimits)$/import Draft.\1/' $here/$m.lean > $here/gen/$m.lean
cd /home/samoradc/SamoraDC/RustWeatherML/formal || exit 1
while :; do for i in 0 1; do exec 8>"$v/lean$i"; if flock -n 8; then
  MEM=7G FIOS=2 LEAN_PATH=$here/lib ../data/cache/pesquisa/codigo/roda cpu timeout 600 lake env lean --run $here/gen/$m.lean; exit $?; fi; done; sleep 1; done
