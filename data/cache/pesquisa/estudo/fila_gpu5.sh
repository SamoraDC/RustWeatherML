#!/bin/bash
# H-M5: the same code, unchanged, on the other variables
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
while [ ! -e .feito/cid_base_3 ]; do sleep 20; done   # the decisive test goes first
for s in 1 2 3; do for v in ws dew gust u v; do faz ma_${v}_$s s8/fold_ma.py $v $s base 01234 passos=600; done; done
echo fim da fila GPU 5
