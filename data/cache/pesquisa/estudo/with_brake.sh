#!/bin/bash
# with_brake.sh queue.sh : thermal brake and queue together; whatever stops first stops the other, so the card never works without the brake
cd "$(dirname "$0")"
GPU_QUENTE=75 GPU_FRIO=69 CPU_PARA=95 W_ALTO=40 W_BAIXO=32 CPU_MAX=86 QMIN=60 QMAX=250 ../venv/bin/python -I -u ../codigo/freio.py & brake=$!
"./$1" & queue=$!
wait -n $brake $queue; kill $brake $queue 2>/dev/null; wait
