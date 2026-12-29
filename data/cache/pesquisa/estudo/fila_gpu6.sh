#!/bin/bash
# H-M6, H-M7
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
for s in 1 2 3; do faz lead_visto_$s s8/lead_ma.py temp $s visto lead_visto; faz lead_fora_$s s8/lead_ma.py temp $s fora lead_fora; done
echo fim da fila GPU 6
