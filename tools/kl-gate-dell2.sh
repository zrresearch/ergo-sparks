#!/bin/bash
# Ergo 2.5 bpw quality check on spark-dell2 (operator go 2026-12-07 ~19:45): the KL gate against our own MXFP8 reference.
#  1. held-out ids: reference/heldout/texts.json (8 passages written in Dec 2026, tools/heldout_texts.py), each cut to
#     BOS + 512 tokens with the checkpoint's tokenizer
#  2. reference: ergo_ref.py, all 64 layers streamed from the MXFP8 snapshot, --all-logits (FP32 logits everywhere)
#  3. EXL3 chained (module by module, ~/ergo/out/ergo-2.5bpw): per-layer rel L2 vs the reference + the KL gate
#  4. EXL3 isolated (each layer fed the reference input): per-layer error of its own, to find any weak layer
# TF32 cuBLAS override of the NGC image unset everywhere. Stages: ids ref chained isolated (default all).
set -uo pipefail
E=~/research/ergo-sparks
SNAP=/home/user/.cache/huggingface/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/badd2eca7a6b08fac13d11766c3b207084f7737c
RUN="docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v $SNAP:/model:ro -w /ergo/src nvcr.io/nvidia/pytorch:26.07-py3 \
  env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
F='^(=+|== PyTorch ==|NVIDIA Release|PyTorch Version|Container image|Copyright|All rights|Various files|GOVERNING|\(found|and the Product|NOTE: |   insufficient|   docker run|W1.*_pytree|  Using CUDA|  See https)|^\s*$'
stages=${*:-ids ref chained isolated}
scp -q $E/reference/ergo_ref.py $E/tools/test_exl3_vs_ref.py $E/reference/heldout/texts.json user@spark-dell2:ergo/src/ || exit 1
for st in $stages; do echo "$(date +%H:%M) == $st"; case $st in
ids)
  ssh user@spark-dell2 "$RUN python -c \"
import json
from tokenizers import Tokenizer
t = Tokenizer.from_file('/model/tokenizer.json'); bos = json.load(open('/model/config.json'))['bos_token_id']
P = json.load(open('texts.json'))
ids = [[bos] + t.encode(p['text'], add_special_tokens=False).ids[:512] for p in P]
json.dump(ids, open('heldout-ids.json', 'w'))
print('heldout', [(p['name'], len(i)) for p, i in zip(P, ids)])
\"" 2>&1 | grep -vE "$F" || exit 1 ;;
ref)
  ssh user@spark-dell2 "$RUN python ergo_ref.py --model /model --layers 64 --prompts heldout-ids.json --out /ergo/runs/ref-heldout.pt --all-logits" 2>&1 \
    | grep --line-buffered -E "^layer|saved|Error|Traceback|^\s+File|Killed|out of memory"
  ssh user@spark-dell2 "ls -la ~/ergo/runs/ref-heldout.pt" || exit 1 ;;
chained)
  ssh user@spark-dell2 "$RUN python test_exl3_vs_ref.py --model /ergo/out/ergo-2.5bpw --ref /ergo/runs/ref-heldout.pt" 2>&1 | grep --line-buffered -vE "$F" ;;
isolated)
  ssh user@spark-dell2 "$RUN python test_exl3_vs_ref.py --model /ergo/out/ergo-2.5bpw --ref /ergo/runs/ref-heldout.pt --isolated" 2>&1 | grep --line-buffered -vE "$F" ;;
esac; done
echo "KL-GATE DONE $(date +%H:%M)"
