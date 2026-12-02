#!/bin/bash
# Full 64-layer ergo_ref on spark-dell2 over the 4 test prompts (layer streaming from the MXFP8 snapshot): the first check
# that the whole model gives sensible next tokens. Prints the top-5 next tokens per prompt.
set -euo pipefail
SNAP=/home/user/.cache/huggingface/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/badd2eca7a6b08fac13d11766c3b207084f7737c
ssh user@spark-dell2 "docker image inspect nvcr.io/nvidia/pytorch:26.07-py3 >/dev/null 2>&1 || docker pull -q nvcr.io/nvidia/pytorch:26.07-py3"
ssh user@spark-dell2 "mkdir -p ~/ergo/src ~/ergo/runs"
scp -q ~/research/ergo-sparks/reference/ergo_ref.py ~/research/ergo-sparks/reference/prompts-l0-7.json user@spark-dell2:ergo/src/
RUN="docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  -v ~/ergo:/ergo -v $SNAP:/model:ro -w /ergo/src nvcr.io/nvidia/pytorch:26.07-py3"
ssh user@spark-dell2 "$RUN python ergo_ref.py --model /model --layers 64 --prompts prompts-l0-7.json --out /ergo/runs/ref-full.pt \
  --stats /ergo/runs/stats-full.json" 2>&1 | grep --line-buffered -E "^layer|saved|stats|Error|Traceback|^\s+File|Killed"
ssh user@spark-dell2 "$RUN python -c \"
import torch, json
from tokenizers import Tokenizer
t = Tokenizer.from_file('/model/tokenizer.json')
r = torch.load('/ergo/runs/ref-full.pt')
for ids, lg in zip(r['ids'], r['last_logits']):
    p = lg[0].float().softmax(-1); v, i = p.topk(5)
    print(repr(t.decode(ids[-12:])), '->', [(t.decode([int(k)]), round(float(x), 3)) for x, k in zip(v, i)])
\"" 2>&1 | grep -- "->"
scp -q user@spark-dell2:ergo/runs/stats-full.json ~/research/ergo-sparks/results/stats-full.json
echo "REF-FULL DONE"
