#!/bin/bash
# GPU queue: one job at a time through the brake; finished lines are skipped
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
faz ma_base_1 s8/fold_ma.py temp 1 base 01234 passos=600
faz ma_sem_1 s8/fold_ma.py temp 1 sem_aprendiz 01234 passos=600 p=0
faz ma_base_2 s8/fold_ma.py temp 2 base 01234 passos=600
faz ma_base_3 s8/fold_ma.py temp 3 base 01234 passos=600
echo fim da fila GPU
