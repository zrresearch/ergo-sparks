#!/bin/bash
# Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks @0e4091a2 (390 GB) from the library to spark-dell1 for the fidelity gate, with a
# disk guard (coordinator 12-11): if spark-dell1's free space drops under 15 GB, the copy is stopped (by PID) and the
# script reports ABORTED. Files are checked against the library blob names (LFS sha256); the repo ships no SHA256SUMS.
set -uo pipefail
T=~/research/ergo-sparks/tools
$T/stage-pack.sh MiaAI/hub/models--Mia-AiLab--Ergo-1.1T-EXL3-4x-DGX-Sparks 0e4091a28801dc0104575e5977dc5f2c6e43b809 spark-dell1 &
sp=$!
while kill -0 $sp 2>/dev/null; do
  free=$(ssh -o BatchMode=yes user@spark-dell1 'df -B1 --output=avail / | tail -1' 2>/dev/null)
  if [ -n "$free" ] && [ "$free" -lt 15000000000 ]; then
    echo "$(date +%H:%M:%S) ABORTED: spark-dell1 free ${free} B < 15 GB"
    for p in $(pgrep -P $sp); do pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; done; kill -TERM $sp
    exit 1
  fi
  sleep 30
done
wait $sp
echo "STAGE-MIA DONE $(date +%H:%M:%S)"
