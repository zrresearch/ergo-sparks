#!/bin/bash
# Run a unit test script in the spark-ergo image on one Dell, as user (uid 1000), no network, the profile's env
# (every -e of the rendered rank script), rank-1 shard read-only at /model, this tools dir at /t, output to
# ~/spark-ergo/bi-out on the node (copied back to ../logs/).
#   run_unit.sh HOST IMAGE SCRIPT [ARGS...]   (extra env: EXTRA="-e K=V ...")
set -uo pipefail
H=$1; IMG=$2; S=$3; shift 3
T=~/research/ergo-sparks/batch-invariant/tools; L=~/research/ergo-sparks/batch-invariant/logs
ENVS=$(grep -o -- "-e [A-Z_0-9]*=[^ ]*" ~/research/ergo-sparks/spark-ergo/launch/rendered/run-r1.sh | grep -v "HOME=\|HF_HUB" | tr '\n' ' ')
ssh -o BatchMode=yes $H "mkdir -p ~/spark-ergo/bi-tools ~/spark-ergo/bi-out ~/spark-ergo/bi-plugin" && rsync -a --delete $T/ $H:spark-ergo/bi-tools/
PLUG=""
if [ -n "${PLUGIN:-}" ]; then   # PLUGIN=1: overlay the working tree's spark_ergo/vllm_plugin (patched python) on the image
  rsync -a --delete --exclude __pycache__ ~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/ $H:spark-ergo/bi-plugin/
  PLUG="-v \$HOME/spark-ergo/bi-plugin:/opt/spark-ergo/spark_ergo/vllm_plugin:ro"
fi
ssh -o BatchMode=yes $H "docker run --rm --gpus all --network none --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  $ENVS ${EXTRA:-} -v \$HOME/spark-ergo/sharded/ergo-mia-exl3-2.50bpw-tp4/rank-1:/model:ro -v \$HOME/spark-ergo/bi-tools:/t:ro \
  -v \$HOME/spark-ergo/bi-out:/out $PLUG --entrypoint python3 $IMG /t/$S $*"
rsync -a $H:spark-ergo/bi-out/ $L/ 2>/dev/null
