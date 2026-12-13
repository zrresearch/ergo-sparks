#!/bin/bash
# TF Ergo exact mode vs her stock image, interleaved boots A1 B1 A2 B2 (A = exact image + TF_ERGO_EXACT=1, B = stock),
# all from SparkMan launcher ln-mxm23i1l-f8e508. Per boot (suite tag e<n>-exact / e<n>-stock):
#   bench on : x1/x2/x4 prose/code/count, T=0 and T=1.0, top_k 20 on every request (her setting), 256 tokens, 3 reps
#   bench off: the same with {"draft": false}
#   A1/B1 also: prefill 4K-262K (suite2 prefillA/B), exact_max text mode (+ draft-off serial), exact_long text mode.
# Ends with the launcher restored to her stock image (no image/extra.env files) and stopped.
set -uo pipefail
M=~/research/ergo-sparks/mia-tf; L=$M/logs; T=~/research/ergo-sparks/tools; B=~/research/ergo-sparks/batch-invariant/tools
URL=http://10.0.0.11:8000; KF=~/.config/mia-ergo/api-key.env; LN=ln-mxm23i1l-f8e508
SM="env SCRATCH=/tmp/claude-0/-projects/bdd84d23-e9b9-4daa-9c44-35638f713fd2/scratchpad ~/research/ergo-sparks/tools/sm-launcher.sh"
IMG=$(cat $M/exact-image)
G="python3 $T/api_gates.py"
run() { local tag=$1 part=$2; shift 2; echo "=== $(date '+%F %T') $tag $part"; "$@" > $L/$tag-$part.txt 2>&1; echo "rc=$?" >> $L/$tag-$part.txt
  grep -E "decode|prefill|PASS|FAIL|equal|rc=|rror" $L/$tag-$part.txt | head -40; }
boot() { local kind=$1
  if [ $kind = exact ]; then ssh -o BatchMode=yes user@spark-max "echo $IMG > ~/mia-ergo/image && echo TF_ERGO_EXACT=1 > ~/mia-ergo/extra.env && rm -f ~/mia-ergo/mode"
  else ssh -o BatchMode=yes user@spark-max 'rm -f ~/mia-ergo/image ~/mia-ergo/extra.env ~/mia-ergo-extra.env ~/mia-ergo/mode'; fi
  $SM start $LN | cut -c1-80; local t0=$(date +%s)
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ]; do
    [ $(( $(date +%s) - t0 )) -gt 2400 ] && { echo "BOOT TIMEOUT $kind"; return 1; }; sleep 10; done
  echo "$(date +%T) $kind healthy after $(( $(date +%s) - t0 )) s"
  ssh -o BatchMode=yes user@spark-max 'docker logs ergo-spark 2>&1 | grep -E "ergo exact|image|fallback" | head -5; docker inspect -f "{{.Config.Image}}" ergo-spark'; }
down() { $SM stop $LN | cut -c1-80
  until [ -z "$(for h in spark-max spark-dell1 spark-dell3 spark-dell2; do ssh -o BatchMode=yes user@$h 'docker ps -q --filter name=ergo-spark'; done)" ]; do sleep 5; done; echo "$(date +%T) down"; }
suite() { local tag=$1 full=$2
  run $tag benchon $G bench --url $URL --api-key-file $KF --streams 1,2,4 --temps 0,1.0 --tokens 256 --reps 3 --prefill "" --extra '{"top_k": 20}'
  run $tag benchoff $G bench --url $URL --api-key-file $KF --streams 1,2,4 --temps 0,1.0 --tokens 256 --reps 3 --prefill "" --extra '{"top_k": 20, "draft": false}'
  if [ $full = 1 ]; then
    run $tag exact python3 $B/exact_max.py --url $URL --api-key-file $KF --tag $tag --out $L --no-logprobs --draft-off-field draft
    run $tag exactlong python3 $B/exact_long.py --url $URL --api-key-file $KF --tag $tag --out $L --no-logprobs
    run $tag prefillA $G bench --url $URL --api-key-file $KF --streams 1 --temps 0 --tokens 8 --reps 2 --prefill 5120,10240,40960,81920 --extra '{"top_k": 20}'
    run $tag prefillB $G bench --url $URL --api-key-file $KF --streams 1 --temps 0 --tokens 8 --reps 1 --prefill 163840,327680 --extra '{"top_k": 20}'
  fi; }
for step in "1 exact 1" "1 stock 1" "2 exact 0" "2 stock 0"; do set -- $step
  boot $2 || { down; continue; }; suite e$1-$2 $3; down; done
ssh -o BatchMode=yes user@spark-max 'rm -f ~/mia-ergo/image ~/mia-ergo/extra.env ~/mia-ergo-extra.env ~/mia-ergo/mode; ls ~/mia-ergo'
for r in spark-dell1 spark-dell3 spark-dell2; do ssh -o BatchMode=yes user@$r 'rm -f ~/mia-ergo-extra.env'; done
echo "MEASURE DONE $(date '+%F %T')"
