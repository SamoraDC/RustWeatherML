#!/bin/bash
# One ordered queue for the card: first what decides the temperature recipe (H-M20), then wind from symmetry (H-W4, H-W5) and the teacher that sees the future (H-L1)
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
until [ -e .feito/lead_plain_extra_1 ]; do sleep 20; done
run lead_issue_1 s11/lead_cities.py 1 raw_issue "columns='issue'" "memory='day1'"
run wind_sym_1 s15/run_wind.py 1 symmetric
run wind_free_1 s15/run_wind.py 1 free "form='free'"
run teacher_1 s16/run_teacher.py 1 teacher
echo end of queue 16
