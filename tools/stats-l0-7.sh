#!/bin/bash
# Max |activation| per stage over layers 0-7 (FP16 headroom check for the ExLlamaV3 port), on spark-pny1.
set -euo pipefail
ssh user@spark-pny1 "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/ergo/pylib -v ~/ergo:/ergo -v ~/models/ergo-mxfp8-l0-7:/model:ro -w /ergo/src \
  nvcr.io/nvidia/pytorch:26.07-py3 python ergo_ref.py --model /model --layers 8 --prompts prompts-l0-7.json \
  --out /ergo/runs/ref-l0-7-b.pt --stats /ergo/runs/stats-l0-7.json" 2>&1 | grep -E "^layer|saved|stats|Error|Traceback|^\s+File|Killed"
ssh user@spark-pny1 cat ergo/runs/stats-l0-7.json > ~/research/ergo-sparks/results/stats-l0-7.json
echo "STATS DONE"
