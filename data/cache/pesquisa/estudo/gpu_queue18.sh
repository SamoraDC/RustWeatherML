#!/bin/bash
# After Amendment 24: seeds 2 and 3 of the recipe for the confirmation, 14 cities
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"; export MEM=12G
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run lead_live_2 s11/lead_cities.py 2 raw_live "columns='live'"
run lead_live_3 s11/lead_cities.py 3 raw_live "columns='live'"
echo "$(date +%H:%M) end of queue 18"
