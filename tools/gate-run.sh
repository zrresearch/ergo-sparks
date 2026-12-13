#!/bin/bash
# Run tools/gate_packs.py on a Dell in the NGC PyTorch container as user (TF32 override unset), our ExLlamaV3 ergo build
# in ~/ergo/exllamav3 + ~/ergo/pylib-exl3 (copied from spark-dell2, the build that scored our pack on 12-07).
#   gate-run.sh HOST MODEL_DIR LAYOUT OUT_NAME REF1 [REF2 ...]     (paths on HOST; REF/OUT relative to ~/ergo/runs)
# ExLlamaV3's GEMM autotuner picks kernel shapes/splits by timing; its choices persist in ~/ergo/tune on HOST so later
# runs reuse them (fresh choices change rounding: the HBP pack's two runs differed without this).
# LAYOUT ergoq1 uses the overlay ~/ergo/overlay-<basename MODEL_DIR>.
set -uo pipefail
H=$1; M=$2; LAY=$3; OUT=$4; shift 4
refs=""; for r in "$@"; do refs+=" --ref /ergo/runs/$r"; done
ov=""; [ "$LAY" = ergoq1 ] || [ "$LAY" = miav2 ] && ov="--overlay /ergo/overlay-$(basename $M)"
scp -q ~/research/ergo-sparks/tools/gate_packs.py user@$H:ergo/src/ || exit 1
ssh user@$H "mkdir -p ~/ergo/tune"
F='^(=+|== PyTorch ==|NVIDIA Release|PyTorch Version|Container image|Copyright|All rights|Various files|GOVERNING|\(found|and the Product|NOTE: |   insufficient|   docker run|W1.*_pytree|  Using CUDA|  See https|WARNING: The NVIDIA)|^\s*$'
echo "$(date '+%F %T') gate $LAY $M -> runs/$OUT on $H"
ssh user@$H "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --user \$(id -u):\$(id -g) -e HOME=/tmp \
  -e PYTHONUNBUFFERED=1 -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e EXLLAMAV3_TUNE_CACHE=/ergo/tune/coop_autotune_v1.bin -e PYTHONPATH=/ergo/exllamav3:/ergo/pylib-exl3 -v ~/ergo:/ergo -v $M:/model:ro -w /ergo/src \
  nvcr.io/nvidia/pytorch:26.07-py3 env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE \
  python gate_packs.py --model /model --layout $LAY $refs --out /ergo/runs/$OUT $ov" 2>&1 | grep --line-buffered -vE "$F"
echo "GATE-RUN DONE $(date '+%F %T') rc ${PIPESTATUS[0]}"
