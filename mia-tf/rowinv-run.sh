#!/bin/bash
# One TF_ERGO_ROWINV harness run on the 4 Dells with the exact-mode image (not a served model: rank 0 runs the check
# after Engine.init and exits 0 PASS / 1 FAIL; the followers get Op.stop). Uses the launcher wrapper on spark-max with
# ~/mia-ergo/image + extra.env + mode=nodraft, then restores the defaults (no image/extra.env/mode files).
#   rowinv-run.sh TAG EXACT(0|1) [SKIP list] [nograph]
# Output: mia-tf/logs/rowinv-TAG.log (rank-0 log), rowinv-TAG.json (summary), r1-3 tails.
set -uo pipefail
TAG=$1; EX=$2; SKIP=${3:-}; NG=${4:-}
IMG=${IMG:-$(cat ~/research/ergo-sparks/mia-tf/exact-image 2>/dev/null)}
L=~/research/ergo-sparks/mia-tf/logs; W=(spark-max spark-dell1 spark-dell3 spark-dell2)
echo "$(date +%T) rowinv $TAG: image $IMG exact=$EX skip=${SKIP:-none} ${NG:+no-graph}"
ssh -o BatchMode=yes user@spark-max "mkdir -p ~/.cache/tensorfold-ergo/nv/rowinv && echo $IMG > ~/mia-ergo/image && echo nodraft > ~/mia-ergo/mode && {
  echo TF_ERGO_EXACT=$EX; [ -n '$SKIP' ] && echo TF_ERGO_EXACT_SKIP=$SKIP; [ -n '$NG' ] && echo TF_ERGO_NO_GRAPH=1
  echo TF_ERGO_ROWINV=/cache/nv/rowinv/ids.json; echo TF_ERGO_ROWINV_OUT=/cache/nv/rowinv/$TAG.json; } > ~/mia-ergo/extra.env && cat ~/mia-ergo/extra.env"
T0=$(date +%s)
ssh -o BatchMode=yes user@spark-max 'cd ~/mia-ergo && ./sparkman-start.sh' > $L/rowinv-$TAG-start.log 2>&1
# wait for rank 0 to exit (the wrapper returns when rank 0 stops running)
until [ "$(ssh -o BatchMode=yes user@spark-max "docker inspect -f '{{.State.Status}}' ergo-spark 2>/dev/null")" = exited ]; do
  [ $(( $(date +%s) - T0 )) -gt 3600 ] && { echo "TIMEOUT: rank 0 still running after 60 min"; break; }; sleep 15; done
RC=$(ssh -o BatchMode=yes user@spark-max "docker inspect -f '{{.State.ExitCode}}' ergo-spark")
ssh -o BatchMode=yes user@spark-max 'docker logs ergo-spark 2>&1' > $L/rowinv-$TAG.log
scp -q user@spark-max:.cache/tensorfold-ergo/nv/rowinv/$TAG.json $L/rowinv-$TAG.json 2>/dev/null
sleep 20
for r in 1 2 3; do echo "== rank $r: $(ssh -o BatchMode=yes user@${W[$r]} "docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' ergo-spark 2>/dev/null")"; ssh -o BatchMode=yes user@${W[$r]} 'docker logs --tail 8 ergo-spark 2>&1'; done > $L/rowinv-$TAG-workers.log
ssh -o BatchMode=yes user@spark-max 'cd ~/mia-ergo && ./sparkman-stop.sh >/dev/null; rm -f ~/mia-ergo/image ~/mia-ergo/extra.env ~/mia-ergo/mode ~/mia-ergo-extra.env'
for r in 1 2 3; do ssh -o BatchMode=yes user@${W[$r]} 'rm -f ~/mia-ergo-extra.env'; done
echo "$(date +%T) rowinv $TAG: rank-0 exit $RC after $(( $(date +%s) - T0 )) s"
grep -E 'ergo exact:|rowinv' $L/rowinv-$TAG.log | tail -25
