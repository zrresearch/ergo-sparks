#!/bin/bash
# A/B for the NGC container's TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1: convert layer 0 only (dense) on spark-pny1 with the
# variable unset and compare Cholesky failures / rfn with the smoke run (variable set: layer 0 rfn 0.022576)
set -euo pipefail
ssh user@spark-pny1 'set -e; d=~/models/ergo-mxfp8-l0-0-cfg1; mkdir -p $d; cd $d
  for f in ../ergo-mxfp8-l0-1-cfg2/*; do b=$(basename $f); [ $b = config.json ] || ln -sfn $f $b; done
  python3 -c "import json; c=json.load(open(\"../ergo-mxfp8-l0-7/config.json\")); c[\"num_hidden_layers\"]=1; json.dump(c, open(\"config.json\",\"w\"), indent=2)"
  rm -rf ~/ergo/out/tf32chk ~/ergo/work/tf32chk'
ssh user@spark-pny1 "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp -e EXL3_CHOLESKY_DUMP=0 \
  -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v ~/models:/models:ro nvcr.io/nvidia/pytorch:26.07-py3 \
  env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE python /ergo/exllamav3/convert.py -i /models/ergo-mxfp8-l0-0-cfg1 -o /ergo/out/tf32chk \
  -w /ergo/work/tf32chk -b 2.5" 2>&1 | grep --line-buffered -E "IMPORTANT|Cholesky|Quantized: (tok|layers\.0|output)|Error|Traceback|All done"
ssh user@spark-pny1 'rm -rf ~/ergo/out/tf32chk ~/ergo/work/tf32chk'
echo "TF32CHK DONE"
