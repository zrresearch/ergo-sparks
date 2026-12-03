#!/bin/bash
# Full Ergo conversion on spark-dell2: MXFP8 snapshot -> EXL3 2.5 bpw (head 6), default calibration (250 x 2048), ergo branch
# (copied from spark-pny1 with its built extension). Container named ergo-convert so the watchdog can read docker logs.
#   RESUME=1  resume from the work dir's checkpoint
#   TF32=1    keep the NGC image's TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 (default: unset it)
set -euo pipefail
SNAP=/home/user/.cache/huggingface/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/badd2eca7a6b08fac13d11766c3b207084f7737c
OUT=/ergo/out/ergo-2.5bpw; WORK=/ergo/work/full
ssh user@spark-dell2 "mkdir -p ~/ergo/out ~/ergo/work; docker rm -f ergo-convert >/dev/null 2>&1 || true"
if [ -n "${TF32:-}" ]; then PRE=""; else PRE="env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"; fi
if [ -n "${RESUME:-}" ]; then CARGS="-w $WORK -r"; else CARGS="-i /model -o $OUT -w $WORK -b 2.5"; fi
ssh user@spark-dell2 "docker run --rm --name ergo-convert --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
  -e EXL3_CHOLESKY_DUMP=0 -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v $SNAP:/model:ro \
  nvcr.io/nvidia/pytorch:26.07-py3 $PRE python /ergo/exllamav3/convert.py $CARGS" 2>&1 \
  | grep --line-buffered -v -E "^ -- Quantized: layers\.[0-9]+\.feed_forward\.experts\.|^ !! Cholesky decomp|^\s*$"
ssh user@spark-dell2 "ls -la ~/ergo/out/ergo-2.5bpw | head -20; du -sh ~/ergo/out/ergo-2.5bpw"
echo "CONVERT-FULL DONE"
