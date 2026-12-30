while pgrep -f "o1/propria.py 0 arv" >/dev/null; do sleep 1; done
../venv/bin/python -u -I o1/propria.py 1 arv > o1/propria_d1.log 2>&1
../venv/bin/python -u -I o1/propria.py 0 perm > o1/propria_d0b.log 2>&1
