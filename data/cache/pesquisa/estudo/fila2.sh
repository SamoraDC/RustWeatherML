#!/bin/bash
# trees trained on absolute error, same tables: the fair comparator (Amendment 11). Temperature first
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if ../codigo/roda cpu $py "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
faz arvl1_temp_1 s8/arvores_tab.py temp 1 l1
for v in ws dew gust u v; do faz arvl1_${v}_1 s8/arvores_tab.py $v 1 l1; done
for s in 2 3; do faz arvl1_temp_$s s8/arvores_tab.py temp $s l1; done
echo fim da fila 2
