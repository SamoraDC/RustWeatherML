#!/bin/bash
# this audit's queue: one heavy job at a time. usage: queue_b.sh "<script args>" ...
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for a in "$@"; do echo "start $(date -u +%H:%M) $a" >> s12/simpler/queue_b.log; FIOS=2 ../codigo/roda cpu ../venv/bin/python -I s12/simpler/$a >> s12/simpler/queue_b.log 2>&1; done; echo "queue done $(date -u +%H:%M)" >> s12/simpler/queue_b.log
