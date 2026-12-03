#!/bin/bash
# Stage an Ergo layers 0-5 test set on spark-dell1 (spark-pny1 is serving): shards 1-7 + configs of the l0-7 subset,
# the ergo exllamav3 tree + pylib-exl3, the test script and ref-l0-7.pt. Then build the extension there.
set -euo pipefail
ssh user@spark-dell1 'mkdir -p ~/ergo/runs ~/ergo/src ~/models/ergo-mxfp8-l0-7'
ssh user@spark-pny1 'cd ~/models/ergo-mxfp8-l0-7 && tar cf - $(ls | grep -v -E "model-0000[89]-")' | ssh user@spark-dell1 'cd ~/models/ergo-mxfp8-l0-7 && tar xf -'
echo "$(date +%H:%M) shards copied"
ssh user@spark-pny1 'cd ~/ergo && tar cf - pylib-exl3 runs/ref-l0-7.pt src' | ssh user@spark-dell1 'cd ~/ergo && tar xf -'
rsync -a --delete --exclude .git --exclude 'build/' --exclude '*.so' ~/research/ergo-sparks/exllamav3/ user@spark-dell1:ergo/exllamav3/
scp -q ~/research/ergo-sparks/tools/test_exl3_vs_ref.py user@spark-dell1:ergo/src/
ssh user@spark-dell1 "docker run --rm --gpus all --ipc=host --user \$(id -u):\$(id -g) -e HOME=/tmp -e MAX_JOBS=16 \
  -e TORCH_CUDA_ARCH_LIST=12.1 -v ~/ergo:/ergo -w /ergo/exllamav3 nvcr.io/nvidia/pytorch:26.07-py3 \
  python setup.py build_ext --inplace" 2>&1 | grep -E "error|Error" | head -5 || true
ssh user@spark-dell1 'ls ~/ergo/exllamav3/*.so'
echo STAGE-DELL1 DONE
