#!/bin/bash
# Reference logits for the model-written gate text on spark-dell2 (MXFP8 snapshot there): render answers.json to token
# ids with the checkpoint's chat template (mw_render.py), then ergo_ref.py all 64 layers, FFN batched over all
# sequences, logits kept only where assistant tokens are scored, no hidden states (disk: ~1 MiB a scored token).
set -uo pipefail
E=~/research/ergo-sparks
SNAP=/home/user/.cache/huggingface/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/badd2eca7a6b08fac13d11766c3b207084f7737c
RUN="docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -v ~/ergo:/ergo -v $SNAP:/model:ro -w /ergo/src nvcr.io/nvidia/pytorch:26.07-py3 \
  env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
scp -q $E/reference/ergo_ref.py $E/reference/mw/mw_render.py $E/reference/mw/answers.json user@spark-dell2:ergo/src/ || exit 1
ssh user@spark-dell2 "$RUN python -I mw_render.py --model /model --answers answers.json --out mw-ids.json" 2>&1 | grep -E "^[a-z_]+-[0-9]|saved|Error|Traceback"
ssh user@spark-dell2 "df -h ~ | tail -1"
ssh user@spark-dell2 "$RUN python ergo_ref.py --model /model --layers 64 --prompts mw-ids.json --out /ergo/runs/ref-mw.pt --all-logits --no-hidden --batch-ffn" 2>&1 \
  | grep --line-buffered -E "^layer|saved|Error|Traceback|^\s+File|Killed|out of memory"
ssh user@spark-dell2 "ls -la ~/ergo/runs/ref-mw.pt; df -h ~ | tail -1"
echo "REF-MW DONE $(date '+%F %T')"
