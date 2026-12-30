#!/bin/bash
cd "$(dirname "$0")"; py="../venv/bin/python -I -u"; m=.feito/controle_sinal_1; [ -e $m ] || { ../codigo/roda gpu $py s8/controle_sinal.py temp 1 && touch $m; }
