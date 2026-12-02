#!/bin/bash
# Sync the ergo branch + test to spark-pny1 and run test_exl3_vs_ref.py on the layers 0-7 source checkpoint (chained, then
# isolated). Args are passed to the test (e.g. --model /models/<exl3 dir> for a conversion).
set -euo pipefail
rsync -a --delete --exclude .git --exclude 'build/' --exclude '*.so' ~/research/ergo-sparks/exllamav3/ user@spark-pny1:ergo/exllamav3/
scp -q ~/research/ergo-sparks/tools/test_exl3_vs_ref.py user@spark-pny1:ergo/src/
ssh user@spark-pny1 'set -e; d=~/models/ergo-mxfp8-l0-7-cfg8; mkdir -p $d; cd $d
  for f in ../ergo-mxfp8-l0-7/*; do b=$(basename $f); [ "$b" = config.json ] || ln -sfn $f $b; done
  python3 -c "import json; c=json.load(open(\"../ergo-mxfp8-l0-7/config.json\")); c[\"num_hidden_layers\"]=8; json.dump(c, open(\"config.json\",\"w\"), indent=2)"'
MODEL=/models/ergo-mxfp8-l0-7-cfg8
for mode in "" "--isolated"; do
  ssh user@spark-pny1 "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
    -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v ~/models:/models:ro -w /ergo/src \
    nvcr.io/nvidia/pytorch:26.07-py3 python test_exl3_vs_ref.py --model $MODEL --ref /ergo/runs/ref-l0-7.pt $mode $*" 2>&1 \
    | grep -v -E "^(=+|== PyTorch ==|NVIDIA Release|PyTorch Version|Container image|Copyright|All rights|Various files|GOVERNING|\(found|and the Product|NOTE: |   insufficient|   docker run|W1.*_pytree|  Using CUDA|  See https)|^\s*$"
done
echo "TEST-EXL3 DONE"
