cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo; export FIOS=6
while pgrep -f "i1/bracos.py E" >/dev/null; do sleep 1; done
../venv/bin/python -u -I i1/direto.py 24,6,3,1 > i1/direto.log 2>&1
