#!/bin/bash
# Amendment 18: wind from symmetry (H-W4) and its control without symmetry (H-W5), seed 1
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
until [ -s s15/wind_pool.npz ]; do sleep 10; done
run wind_sym_1 s15/run_wind.py 1 symmetric
run wind_free_1 s15/run_wind.py 1 free "form='free'"
echo end of queue 14
