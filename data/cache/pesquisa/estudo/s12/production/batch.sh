#!/bin/bash
# several short runs, one after the other (a few minutes each)
cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo
while read -r line; do [ -z "$line" ] && continue; FIOS=2 timeout 900 ../codigo/roda cpu ../venv/bin/python -I s12/production/$line 2>&1 | grep -v "done before\|loaded" >> "$1"; done
