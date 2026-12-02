#!/bin/bash
# Conversion smoke test on spark-pny1: layers 0-1 (dense + first MoE) + embedding/head of the MXFP8 source at 2.5 bpw with the
# ergo branch, default calibration; then the converted model vs ergo_ref, isolated per layer.
set -euo pipefail
rsync -a --delete --exclude .git --exclude 'build/' --exclude '*.so' ~/research/ergo-sparks/exllamav3/ user@spark-pny1:ergo/exllamav3/
ssh user@spark-pny1 'set -e; d=~/models/ergo-mxfp8-l0-1-cfg2; mkdir -p $d; cd $d
  for f in ../ergo-mxfp8-l0-7/*; do b=$(basename $f); case $b in config.json|model-0000[4-9]-*) ;; *) ln -sfn $f $b;; esac; done
  python3 -c "import json; c=json.load(open(\"../ergo-mxfp8-l0-7/config.json\")); c[\"num_hidden_layers\"]=2; json.dump(c, open(\"config.json\",\"w\"), indent=2)"
  [ -n "'"${RESUME:-}"'" ] || rm -rf ~/ergo/out/l0-1-2.5bpw ~/ergo/work/l0-1; mkdir -p ~/ergo/out ~/ergo/work'
DOCKER="docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp -e EXL3_CHOLESKY_DUMP=0 \
  -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v ~/models:/models:ro nvcr.io/nvidia/pytorch:26.07-py3"
FILTER='^(=+|== PyTorch ==|NVIDIA Release|PyTorch Version|Container image|Copyright|All rights|Various files|GOVERNING|\(found|and the Product|NOTE: |   insufficient|   docker run|W1.*_pytree|  Using CUDA|  See https)|^\s*$'
if [ -n "${RESUME:-}" ]; then CARGS="-w /ergo/work/l0-1 -r"; else CARGS="-i /models/ergo-mxfp8-l0-1-cfg2 -o /ergo/out/l0-1-2.5bpw -w /ergo/work/l0-1 -b 2.5"; fi
ssh user@spark-pny1 "$DOCKER python /ergo/exllamav3/convert.py $CARGS" 2>&1 | grep --line-buffered -v -E "$FILTER"
ssh user@spark-pny1 "ls -la ~/ergo/out/l0-1-2.5bpw; du -sh ~/ergo/out/l0-1-2.5bpw"
ssh user@spark-pny1 "$DOCKER sh -c 'cd /ergo/src && python test_exl3_vs_ref.py --model /ergo/out/l0-1-2.5bpw --ref /ergo/runs/ref-l0-7.pt --isolated'" \
  2>&1 | grep --line-buffered -v -E "$FILTER"
echo "SMOKE DONE"
