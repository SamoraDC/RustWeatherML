#!/bin/bash
# Amendment 19: the teacher that sees the future (H-L1), seed 1
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
until [ -e .feito/wind_free_1 ]; do sleep 20; done
run teacher_1 s16/run_teacher.py 1 teacher
echo end of queue 15
