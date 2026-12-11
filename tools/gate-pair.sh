#!/bin/bash
# Run the gate once to warm the autotune cache, then twice (same pack, same refs) and compare the per-position arrays bit for bit.
#   gate-pair.sh HOST MODEL_DIR LAYOUT NAME REF...   -> runs/NAME-r1.pt, runs/NAME-r2.pt
set -uo pipefail
H=$1; M=$2; LAY=$3; N=$4; shift 4
T=~/research/ergo-sparks/tools
$T/gate-run.sh $H $M $LAY $N-r0.pt "$@"   # warm-up: fills the autotune cache
$T/gate-run.sh $H $M $LAY $N-r1.pt "$@"
$T/gate-run.sh $H $M $LAY $N-r2.pt "$@"
scp -q $T/gate_compare.py user@$H:ergo/src/
ssh user@$H "docker run --rm --user \$(id -u):\$(id -g) -e HOME=/tmp -v ~/ergo:/ergo -w /ergo/src nvcr.io/nvidia/pytorch:26.07-py3 python -I gate_compare.py /ergo/runs/$N-r1.pt /ergo/runs/$N-r2.pt" 2>&1 | grep -E "positions|DETERMINISTIC"
echo "GATE-PAIR DONE $(date '+%F %T')"
