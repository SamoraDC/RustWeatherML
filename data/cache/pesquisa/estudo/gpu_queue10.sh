#!/bin/bash
# Amendment 14: nine physical columns (H-P2) and their placebo. Temperature, seed 1
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
FIOS=2 ../codigo/roda cpu $py s11/build_table.py && FIOS=2 ../codigo/roda cpu $py s11/build_table.py placebo || exit 1
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run var_phys_1 s11/run_pool.py temp 1 phys per_direction=False table="'explora_pool_temp_phys_p3'"
run var_physplacebo_1 s11/run_pool.py temp 1 physplacebo per_direction=False table="'explora_pool_temp_phys_placebo_p3'"
echo end of queue 10
