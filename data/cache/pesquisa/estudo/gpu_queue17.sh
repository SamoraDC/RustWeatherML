#!/bin/bash
# After Amendment 23, seed 1: cheap retraining (H-M22, H-M23), inputs as in the daily job (H-M24), wind from symmetry (H-W4, H-W5), the teacher that sees the future (H-L1), extra stations (H-M19)
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"; export MEM=12G
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run lead_cities_only_1 s11/lead_cities.py 1 raw_cities "columns='plain'" pool=False
run lead_refresh_1 s11/lead_cities.py 1 raw_refresh "columns='plain'" pool=False "warm='raw_plain'" steps=400 lr=5e-4
[ -s s5/cid_cru_temp_live.npz ] || MEM=6G ../codigo/roda cpu $py s11/issue_view.py live
run lead_live_1 s11/lead_cities.py 1 raw_live "columns='live'"
run wind_sym_1 s15/run_wind.py 1 symmetric
run wind_free_1 s15/run_wind.py 1 free "form='free'"
run teacher_1 s16/run_teacher.py 1 teacher
run lead_plain_extra_1 s11/lead_cities.py 1 raw_plain_extra "columns='plain'" extra=True
echo "$(date +%H:%M) end of queue 17"
