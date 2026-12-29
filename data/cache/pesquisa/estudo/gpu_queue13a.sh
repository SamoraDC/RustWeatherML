#!/bin/bash
# Candidate for the confirmation at the 14 cities, seed 1: raw inputs + plain history columns, lead known, 1800 steps, exact variance; then the same with 71 extra stations (H-M19)
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run lead_plain_1 s11/lead_cities.py 1 raw_plain "columns='plain'"
until [ -s s5/extra_cru_temp_plain.npz ]; do sleep 10; done
run lead_plain_extra_1 s11/lead_cities.py 1 raw_plain_extra "columns='plain'" extra=True
echo end of queue 13
