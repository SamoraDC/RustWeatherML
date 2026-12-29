#!/bin/bash
# usage: roda.sh log script jobs...   (sequential, one process)
cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo; export FIOS=6; L=$1; S=$2; shift 2
../venv/bin/python -u -I l1/$S "$@" > l1/$L 2>&1
