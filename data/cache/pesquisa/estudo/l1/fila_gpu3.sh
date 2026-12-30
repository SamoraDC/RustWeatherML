#!/bin/bash
cd /home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo; export FIOS=6 MOTOR=gpu; P="../venv/bin/python -u -I"; L=l1/gpu.log
until grep -q "net real agn 3 " $L; do sleep 3; done
pkill -f l1/fila_gpu.sh; sleep 1; pkill -f "l1/a2_mestre.py mestre v3 1 real"; sleep 1
$P l1/a4c_variantes.py fixo:v3 1,2,3 >> $L 2>&1; $P l1/a4c_variantes.py fixo:agn 1,2,3 >> $L 2>&1
$P l1/a4c_variantes.py fora:agn 1,2,3 >> $L 2>&1; $P l1/a4c_variantes.py arvfora:agn 1,2,3 >> $L 2>&1
for s in 1 2 3; do $P l1/a2_mestre.py mestre v3 $s real >> $L 2>&1; $P l1/a2_mestre.py aluno v3 $s real pool_0,pool_0.5,pool_1 >> $L 2>&1; done
for s in 1 2 3; do $P l1/a2_mestre.py aluno v3 $s real reg_0,reg_1,cid_0,cid_1 >> $L 2>&1; done
$P l1/a1_simples.py seed:v3:1 seed:v3:2 seed:v3:3 l1:v3:1 l1:v3:2 l1:v3:3 mono:v3:1 mono:v3:2 mono:v3:3 rec6:v3:1 rec6:v3:2 rec6:v3:3 rec12:v3:1 rec12:v3:2 rec12:v3:3 lr025:v3:1 lr025:v3:2 lr025:v3:3 >> $L 2>&1
$P l1/a4c_variantes.py fixofalso:v3 1,2,3 >> $L 2>&1
$P l1/a2b_variancia.py 1,2,3 >> $L 2>&1
for s in 1 2 3; do $P l1/a2_mestre.py mestre v3 $s falso >> $L 2>&1; $P l1/a2_mestre.py aluno v3 $s falso pool_0.5,pool_1 >> $L 2>&1; done
$P l1/a1_simples.py seed:v3:4 seed:v3:5 seed:v3:6 seed:v3:7 seed:v3:8 seed:v3:9 seed:v3:10 >> $L 2>&1
$P l1/a4c_variantes.py fixo:uniao 1,2,3 >> $L 2>&1
for s in 1 2 3; do $P l1/a2_mestre.py mestre agn $s real >> $L 2>&1; $P l1/a2_mestre.py aluno agn $s real pool_0,pool_0.5,pool_1 >> $L 2>&1; done
for s in 1 2 3; do $P l1/a2_mestre.py aluno v3 $s real reg_0.5,cid_0.5 >> $L 2>&1; done
$P l1/a4c_variantes.py fixo:v3 4,5,6,7,8,9,10 >> $L 2>&1
echo FIM >> $L
