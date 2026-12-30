cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo; export FIOS=6
while pgrep -f "i1/bracos.py CD" >/dev/null; do sleep 1; done
../venv/bin/python -u -I i1/escalas.py > i1/escalas.log 2>&1
../venv/bin/python -u -I i1/bracos.py P > i1/bracos_P.log 2>&1
../venv/bin/python -u -I i1/nao_vista.py loo > i1/nv_loo.log 2>&1
../venv/bin/python -u -I i1/nao_vista.py seen > i1/nv_seen.log 2>&1
