#!/bin/bash
# pending experiments, one at a time, inside the thermal brake. A line already done (marker file) is skipped, so the queue can be stopped and restarted.
cd "$(dirname "$0")"; mkdir -p .feito; r=../codigo/roda; py="../venv/bin/python -I -u"
faz(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) inicio $m"; if "$@"; then touch $m; echo "$(date +%H:%M) fim $m"; else echo "$(date +%H:%M) FALHOU $m"; fi; }
faz fold_reg_1 $r cpu $py s4/arvores_fold.py 1 regression
faz zp_1 $r cpu $py s4/arvores_pool.py ZP 1
faz up_2 $r cpu $py s4/arvores_pool.py UP 2
faz up_3 $r cpu $py s4/arvores_pool.py UP 3
PRE=1 faz pre_up_2 $r cpu $py s4/arvores_pool.py UP 2
PRE=1 faz pre_up_3 $r cpu $py s4/arvores_pool.py UP 3
faz fold_l1_1 $r cpu $py s4/arvores_fold.py 1 regression_l1
faz dew_1 $r cpu $py s5/arvores_var.py dew 1
faz temp_1 $r cpu $py s5/arvores_var.py temp 1
faz chuva_3 $r cpu $py s6/chuva.py 3
faz chuva_fora_1 $r cpu $py s6/chuva_fora.py 1
faz chuva_fora_2 $r cpu $py s6/chuva_fora.py 2
faz chuva_fora_3 $r cpu $py s6/chuva_fora.py 3
faz quantidade_1 $r cpu $py s6/quantidade.py 1
faz spc_1 $r cpu $py s4/arvores_pool.py SPC 1
echo fim da fila
