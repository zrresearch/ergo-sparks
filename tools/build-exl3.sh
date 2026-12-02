#!/bin/bash
# Build ExLlamaV3's CUDA extension in place (sm_121) on spark-pny1 from ~/ergo/exllamav3 (synced from the ergo branch),
# in the NGC PyTorch 26.07 container, as the user user. Python-only changes after this need no rebuild.
set -euo pipefail
rsync -a --delete --exclude .git --exclude 'build/' --exclude '*.so' ~/research/ergo-sparks/exllamav3/ user@spark-pny1:ergo/exllamav3/
ssh user@spark-pny1 "docker run --rm --gpus all --ipc=host --user \$(id -u):\$(id -g) -e HOME=/tmp -e MAX_JOBS=16 \
  -e TORCH_CUDA_ARCH_LIST=12.1 -v ~/ergo:/ergo -w /ergo/exllamav3 nvcr.io/nvidia/pytorch:26.07-py3 \
  python setup.py build_ext --inplace" 2>&1 | grep -v -E "^\[[0-9]+/[0-9]+\]|warning|^ *\||^ *\^|note:|In file included|^\s*$" | tail -30
ssh user@spark-pny1 "ls ~/ergo/exllamav3/*.so"
echo "BUILD DONE"
