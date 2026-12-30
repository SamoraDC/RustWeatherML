#!/bin/bash
# this audit's own queue: one training at a time, two threads. usage: queue_a.sh "<args of trees.py>" ["<args>" ...]
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for a in "$@"; do FIOS=2 ../codigo/roda cpu ../venv/bin/python -I s12/simpler/trees.py $a 2>&1 | grep -v Warning >> s12/simpler/trees.log; done
echo "queue done: $*" >> s12/simpler/trees.log
