#!/bin/bash
# waits for the first batch, then runs the rest one by one
cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo
while pgrep -f "s12/production/batch.sh s12/production/out/p10.txt" > /dev/null; do sleep 3; done
r() { FIOS=2 timeout 1500 ../codigo/roda cpu ../venv/bin/python -I s12/production/$1 "${@:3}" >> s12/production/out/$2 2>&1; echo "[exit $? $1 ${*:3}]" >> s12/production/out/$2; }
r p14_check_cities.py p14.txt
r p11_rebuild.py p11.txt 62 92
r p15_stress_cities.py p15.txt miss:icon:0 miss:ecmwf:0 miss:icon:7 kmh
r p18_students.py p18.txt
r p15_stress_cities.py p15.txt step:ecmwf:1:56 out:30 stuck:5 bias:5:5
r p16_issue_time.py p16.txt 9
r p15_stress_cities.py p15.txt stale:icon:7 stale:ecmwf:7 out:10 miss:gfs:0
r p17_nudge.py p17b.txt raw_plain
r p11_rebuild.py p11b.txt 30 180
r p10_full.py p10.txt round
