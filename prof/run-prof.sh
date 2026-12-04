#!/usr/bin/env bash
# Profile a 2-layer Ergo conversion (dense layer 0 + MoE layer 1, 2.5 bpw, the ergo branch build that is converting
# the full model) on spark-dell3, after the Bolt v1 job and the copy. GPU utilization sampled alongside.
set -uo pipefail
until grep -q "BOLT-V1 DONE" ~/research/learning-spark-builds/fitplan/bolt-v1.log && grep -q "PREP DONE" ~/research/ergo-sparks/logs/prof-prep.log; do
  grep -qE "Error|error|Traceback" ~/research/ergo-sparks/logs/prof-prep.log && { echo "prep Error"; exit 1; }
  sleep 60; done
H=spark-dell3
scp -q ~/research/ergo-sparks/prof/prof_convert.py user@$H:ergo-prof/
ssh user@$H 'cd ~/ergo-prof/model && python3 -c "import json; c=json.load(open(\"config.json\")); c[\"num_hidden_layers\"]=2; json.dump(c, open(\"config.json\",\"w\"), indent=2)"; rm -rf ~/ergo-prof/out ~/ergo-prof/work; mkdir -p ~/ergo-prof/out ~/ergo-prof/work'
echo "$(date +%H:%M) profile start"
ssh user@$H 'nohup nvidia-smi dmon -s u -d 10 > ~/ergo-prof/dmon.log 2>&1 & echo $! > ~/ergo-prof/dmon.pid'
ssh user@$H "docker run --rm --name ergo-prof --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
  -e EXL3_CHOLESKY_DUMP=0 -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo-prof:/ergo -v ~/ergo-prof/model:/model:ro \
  nvcr.io/nvidia/pytorch:26.07-py3 env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE python /ergo/prof_convert.py /ergo/prof.json -- -i /model -o /ergo/out -w /ergo/work -b 2.5" 2>&1 \
  | grep --line-buffered -v -E "^ -- Quantized: layers\.[0-9]+\.feed_forward\.experts\.|^ !! Cholesky decomp|^\s*$|NOTE|NVIDIA|Copyright|license|https|Container|Various|govern|By pulling|rights reserved"
ssh user@$H 'kill $(cat ~/ergo-prof/dmon.pid); cat ~/ergo-prof/prof.json'
echo "PROF DONE $(date +%H:%M)"
