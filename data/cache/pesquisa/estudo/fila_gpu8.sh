#!/bin/bash
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
while [ ! -e .feito/abl_grande_1 ] || [ ! -e .feito/lead_visto_1 ]; do sleep 20; done
faz ma_longo_1 s8/fold_ma.py temp 1 longo 01234 passos=1800
faz cru_longo_1 s8/fold_ma.py cru_temp 1 longo 01234 passos=1800
faz cru_p64_1 s8/fold_ma.py cru_temp 1 p64 01234 passos=1800 p=64
echo fim da fila GPU 8
