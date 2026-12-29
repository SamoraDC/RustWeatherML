cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo; export FIOS=6; P="../venv/bin/python -u -I"
$P i1/empilhado.py > i1/empilhado.log 2>&1
$P i1/variantes.py linha_agn > i1/variantes_agn.log 2>&1
$P i1/direto.py 24 > i1/direto.log 2>&1
