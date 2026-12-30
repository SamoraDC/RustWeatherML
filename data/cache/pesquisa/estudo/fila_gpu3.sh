#!/bin/bash
# raw inputs only (no filter, no trees): H-M4
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
faz cru_fold_1 s8/fold_ma.py cru_temp 1 base 01234 passos=600
faz cru_cid_1 s8/cid_ma.py cru_temp 1 base passos=600
faz cru_fold_2 s8/fold_ma.py cru_temp 2 base 01234 passos=600
faz cru_fold_3 s8/fold_ma.py cru_temp 3 base 01234 passos=600
for s in 2 3; do faz cru_cid_$s s8/cid_ma.py cru_temp $s base passos=600; done
echo fim da fila GPU 3
