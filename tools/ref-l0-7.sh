#!/bin/bash
# Step 1 on spark-pny1: run the standalone reference over the cut-down layers 0-7, then check it layer by layer against
# transformers' ErgoForCausalLM. Both in the NGC PyTorch container with transformers @626e62ef from ~/ergo/pylib.
set -euo pipefail
run() { ssh user@spark-pny1 "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/ergo/pylib -v ~/ergo:/ergo -v ~/models/ergo-mxfp8-l0-7:/model:ro -w /ergo/src \
  nvcr.io/nvidia/pytorch:26.07-py3 $*" 2>&1 | grep -v -E "^(=+|== PyTorch ==|NVIDIA Release|PyTorch Version|Container image|Copyright|All rights|Various files|GOVERNING|\(found|and the Product|NOTE: |   insufficient|   docker run|W1.*_pytree)" ; }
[ -n "${SKIP_REF:-}" ] || run python ergo_ref.py --model /model --layers 8 --prompts prompts-l0-7.json --out /ergo/runs/ref-l0-7.pt
run python xcheck_hf.py --model /model --ref /ergo/runs/ref-l0-7.pt --start ${XSTART:-0}
echo "REF-L0-7 DONE"
