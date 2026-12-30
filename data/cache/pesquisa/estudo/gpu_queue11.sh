#!/bin/bash
# Amendment 15: raw inputs with the lead known, cities in training (H-M18)
cd "$(dirname "$0")"; mkdir -p .feito; py="../venv/bin/python -I -u"
run(){ m=.feito/$1; shift; [ -e $m ] && return; echo "$(date +%H:%M) start $m"; if ../codigo/roda gpu $py "$@"; then touch $m; echo "$(date +%H:%M) end $m"; else echo "$(date +%H:%M) FAILED $m"; fi; }
run raw_lead_seen_1 s8/lead_ma.py cru_temp 1 visto lead_visto
echo end of queue 11
