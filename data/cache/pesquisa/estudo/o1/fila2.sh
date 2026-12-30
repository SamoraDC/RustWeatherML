while pgrep -f "o1/frentes.py 0" >/dev/null; do sleep 1; done
../venv/bin/python -u -I o1/viz.py 0 bpro,bviz,bvizp > o1/viz_d0.log 2>&1
../venv/bin/python -u -I o1/viz.py 1 bpro,bviz > o1/viz_d1.log 2>&1
../venv/bin/python -u -I o1/frentes.py 1 > o1/frentes_d1.log 2>&1
../venv/bin/python -u -I o1/teto.py 1 > o1/teto_d1.log 2>&1
