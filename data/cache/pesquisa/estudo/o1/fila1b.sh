V="../venv/bin/python -u -I"
while pgrep -f "o1/propria.py 1 arv" >/dev/null; do sleep 1; done
$V o1/avalia.py propria 1 > o1/aval_propria_d1.log 2>&1
$V o1/fresco.py 1 > o1/fresco_d1.log 2>&1
$V o1/propria.py 0 perm > o1/propria_d0b.log 2>&1
$V o1/avalia.py propria 0 arv:perm,perm:raft5 > o1/aval_ctl_d0.log 2>&1
