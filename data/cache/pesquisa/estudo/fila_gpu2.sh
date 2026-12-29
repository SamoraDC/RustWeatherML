#!/bin/bash
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
for s in 1 2 3; do faz cid_base_$s s8/cid_ma.py temp $s base passos=600; done
for s in 1 2 3; do PRE=1 faz pre_cid_base_$s s8/cid_ma.py temp $s base passos=600; done
for s in 1 2 3; do faz cid_sem_$s s8/cid_ma.py temp $s sem_aprendiz passos=600 p=0; done
echo fim da fila GPU 2
