#!/bin/bash
# Amendment 16: light physical columns (H-P3), plain history columns (H-P4), placebo of H-P2. Seed 1
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"; rm -f .feito/var_physplacebo_1
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run raw_light_1 s11/run_pool.py cru_temp 1 light per_direction=False table="'cru_temp_light_p3'"
run raw_plain_1 s11/run_pool.py cru_temp 1 plain per_direction=False table="'cru_temp_plain_p3'"
run var_physplacebo_1 s11/run_pool.py temp 1 physplacebo per_direction=False table="'explora_pool_temp_phys_placebo_p3'"
echo end of queue 12
