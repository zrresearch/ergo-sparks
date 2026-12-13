#!/bin/bash
# Build spark-ergo-exl3:bi-<commit> on all 4 Dells from the spark-ergo-run branch head (plugin dir only, on top of
# spark-ergo-exl3:d7f8397, which stays tagged). Prints a content hash of the plugin dir inside each image.
set -uo pipefail
R=~/research/ergo-sparks/third_party/spark-ergo-run; B=~/research/ergo-sparks/batch-invariant
C=$(git -C $R rev-parse --short HEAD); IMG=spark-ergo-exl3:bi-$C
[ -z "$(git -C $R status --porcelain -- spark_ergo)" ] || { echo "BUILD FAILED: uncommitted plugin changes"; exit 1; }
tmp=$(mktemp -d); git -C $R archive HEAD spark_ergo/vllm_plugin | tar -x -C $tmp; cp $B/build/Dockerfile.bi $tmp/spark_ergo/vllm_plugin/Dockerfile.bi
for h in spark-dell1 spark-dell2 spark-dell3 spark-max; do
  ( ssh $h "mkdir -p spark-ergo/bi-build/$C" && rsync -a --delete $tmp/spark_ergo/vllm_plugin/ $h:spark-ergo/bi-build/$C/ \
    && ssh $h "cd spark-ergo/bi-build/$C && docker build -q -f Dockerfile.bi -t $IMG . >/dev/null && docker run --rm --network none --user \$(id -u):\$(id -g) --entrypoint bash $IMG -c 'cd /opt/spark-ergo/spark_ergo/vllm_plugin && find . -name \"*.py\" | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16'" \
    | sed "s/^/$h $IMG plugin-sha /" || echo "BUILD FAILED $h" ) &
done; wait; rm -rf $tmp
echo "local plugin-sha $(cd $R && git archive HEAD spark_ergo/vllm_plugin | tar -x -O >/dev/null; t=$(mktemp -d); git archive HEAD spark_ergo/vllm_plugin | tar -x -C $t; cd $t/spark_ergo/vllm_plugin && find . -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16; rm -rf $t)"
