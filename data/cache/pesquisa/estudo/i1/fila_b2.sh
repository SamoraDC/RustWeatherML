cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo; export FIOS=6; P="../venv/bin/python -u -I"
while pgrep -f "i1/variantes.py" >/dev/null; do sleep 1; done
$P i1/arredonda.py > i1/arredonda.log 2>&1
$P i1/dia.py fixa > i1/dia_fixa.log 2>&1; $P i1/dia_resumo.py fixa > i1/dia_resumo_fixa.log 2>&1
$P i1/bracos.py P0 > i1/bracos_P0.log 2>&1
$P i1/empilhado.py > i1/empilhado.log 2>&1
$P i1/direto.py 24 > i1/direto.log 2>&1
