#!/bin/bash
# Amendment 13: exact variance (H-M15), one memory length per direction (H-M16), absolute error as loss (H-M17). Temperature, seed 1
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run var_sum_1 s11/run_pool.py temp 1 sum per_direction=False
run var_rates_1 s11/run_pool.py temp 1 rates per_direction=True
run var_mae_1 s11/run_pool.py temp 1 mae per_direction=False loss="'mae'"
echo end of queue 9
