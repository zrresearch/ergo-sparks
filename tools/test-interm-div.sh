#!/bin/bash
# The interm_div fix vs the reference: ExLlamaV3 on the unquantized MXFP8 source (layers 0-5, so layer 5 runs with the
# scaled experts), isolated per layer against ref-l0-7.pt, on spark-dell1. Before the fix (step 2): isolated <= 6e-3.
set -euo pipefail
ssh user@spark-dell1 'set -e; d=~/models/ergo-mxfp8-l0-5-cfg6; mkdir -p $d; cd $d
  for f in ../ergo-mxfp8-l0-7/*; do b=$(basename $f); [ $b = config.json ] || ln -sfn $f $b; done
  python3 -c "import json; c=json.load(open(\"../ergo-mxfp8-l0-7/config.json\")); c[\"num_hidden_layers\"]=6; json.dump(c, open(\"config.json\",\"w\"), indent=2)"'
ssh user@spark-dell1 "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v ~/models:/models:ro nvcr.io/nvidia/pytorch:26.07-py3 \
  sh -c 'cd /ergo/src && python test_exl3_vs_ref.py --model /models/ergo-mxfp8-l0-5-cfg6 --ref /ergo/runs/ref-l0-7.pt --isolated'" \
  2>&1 | grep --line-buffered -E "^(embedding|layer|WORST)|Error|Traceback"
echo "TEST-INTERM-DIV DONE"
