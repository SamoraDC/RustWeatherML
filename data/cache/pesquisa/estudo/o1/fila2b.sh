V="../venv/bin/python -u -I"
$V o1/viz.py 0 bpro,bviz,bvizp > o1/viz_d0.log 2>&1
$V o1/avalia.py viz 0 > o1/aval_viz_d0.log 2>&1
$V o1/extra.py 0 > o1/extra_d0.log 2>&1
$V o1/frentes.py 0 fresco > o1/frentes_fresco.log 2>&1
$V o1/viz.py 1 bpro,bviz > o1/viz_d1.log 2>&1
$V o1/avalia.py viz 1 > o1/aval_viz_d1.log 2>&1
$V o1/extra.py 1 > o1/extra_d1.log 2>&1
$V o1/frentes.py 1 > o1/frentes_d1.log 2>&1
$V o1/teto.py 1 > o1/teto_d1.log 2>&1
