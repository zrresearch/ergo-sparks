#!/bin/bash
# Batch-invariant spark-ergo: speed per piece (leave-one-out on the BI image) + fidelity and long exact on base/bi6.
# One boot per mode through launcher ln-mxk88k7y-6c17e8, in the order given (interleave base and bi6 for drift).
#   pieces2.sh MODE...    MODE = mode-file value (bi6, bi6-nodense, ...) or base (the shipped profile, d7f8397); bi9 and nodraft-bi9 also get exact_diag x2 + api_gates exact + exact_max (8 seqs, 10, 16)
# Per boot: api_gates bench (1 and 4 streams, T=0, prose/code/count, 256 tokens, 3 reps; prefill 8K and 32K cold);
# base, bi9 and nodraft-bi9 boots also run kl_api.py (held-out prompt logprobs + decode logprobs) and exact_long.py.
set -uo pipefail
LN=ln-mxk88k7y-6c17e8; URL=http://10.0.0.11:8000; KEYF=~/.config/spark-ergo/api-key.env
T=~/research/ergo-sparks/tools; B=~/research/ergo-sparks/batch-invariant; L=$B/logs/pieces3; mkdir -p $L $B/logs/kl
W=(spark-max spark-dell1 spark-dell3 spark-dell2); cn() { [ "$1" = 0 ] && echo spark-ergo-r0b || echo spark-ergo-r$1; }  # rank-0 name: stale dockerd reservation on spark-max (18:2x)
 declare -A N
# a container being destroyed can hold its name for a minute after it leaves "docker ps" (spark-max, 18:14), so wait
# until "docker inspect" no longer finds any rank's container, then let the daemon settle
stop() { $T/sm-launcher.sh stop $LN >/dev/null; for i in $(seq 60); do n=0; for r in 0 1 2 3; do ssh ${W[$r]} "docker inspect $(cn $r) >/dev/null 2>&1" && n=$((n + 1)); done; [ $n = 0 ] && { sleep 15; return 0; }; sleep 5; done; echo "WARN containers still present"; }
for v in "$@"; do
  N[$v]=$(( ${N[$v]:-0} + 1 )); tag=$v-${N[$v]}
  echo "===== $(date +%T) mode $v (run $tag)"
  stop   # never measure a server left from before: the launcher's start does not replace a running one
  if [ "$v" = base ]; then ssh spark-max 'rm -f ~/spark-ergo/mode'; else ssh spark-max "echo $v > ~/spark-ergo/mode"; fi
  $T/sm-launcher.sh start $LN >/dev/null; t0=$(date +%s); ok=0; sleep 30
  while [ $(( $(date +%s) - t0 )) -lt 1200 ]; do
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && { ok=1; break; }
    if [ $(( $(date +%s) - t0 )) -gt 60 ]; then bad=""; for r in 0 1 2 3; do s=$(ssh ${W[$r]} "docker inspect -f '{{.State.Status}}' $(cn $r) 2>/dev/null"); [ "$s" = running ] || bad="$bad r$r=$s"; done
      [ -n "$bad" ] && { echo "BOOT FAILED $v:$bad"; ssh ${W[0]} "docker logs --tail 40 spark-ergo-r0b 2>&1" | cut -c1-300 > $L/$tag-bootfail.txt; break; }; fi
    sleep 10
  done
  for r in 0 1 2 3; do ssh ${W[$r]} "mkdir -p ~/spark-ergo/bi-logs; nohup docker logs -f $(cn $r) > ~/spark-ergo/bi-logs/$tag-r$r.log 2>&1 < /dev/null &" ; done   # kept after the stop
  if [ $ok = 1 ]; then
    echo "$(date +%T) healthy after $(( $(date +%s) - t0 )) s; image $(ssh spark-max "docker inspect spark-ergo-r0b --format '{{.Config.Image}}'"); env: $(ssh spark-max "docker exec spark-ergo-r0b env" | grep -E 'SPARK_ERGO_BI_(DENSE|ROUTER=|ATTN)|INT8_MM|DECODE_RS_MIN|ALLREDUCE_CAP' | sort | tr '\n' ' ')"
    python3 $T/api_gates.py bench --url $URL --api-key-file $KEYF --streams 1,4 --temps 0 --tokens 256 --reps 3 --prefill 8192,32768 > $L/$tag-speed.txt 2>&1
    grep -E "decode|prefill" $L/$tag-speed.txt
    if [ "$v" = bi11 ] || [ "$v" = nodraft-bi11 ]; then
      for pass in 1 2; do python3 $T/exact_diag.py --url $URL --api-key-file $KEYF --tag $tag-$pass --out $L > $L/$tag-diag$pass.txt 2>&1; echo "exact_diag pass $pass: $(grep -c ': same' $L/$tag-diag$pass.txt) same, $(grep -c 'DIFF' $L/$tag-diag$pass.txt) DIFF"; done
      python3 $T/api_gates.py exact --url $URL --api-key-file $KEYF > $L/$tag-exact.txt 2>&1; echo "api_gates exact rc=$? $(tail -1 $L/$tag-exact.txt)"
      python3 $B/tools/exact_max.py --url $URL --api-key-file $KEYF --tag $tag --out $L > $L/$tag-max.txt 2>&1; echo "exact_max rc=$?"; tail -n +2 $L/$tag-max.txt
    fi
    if [ "$v" = base ] || [ "$v" = bi11 ] || [ "$v" = nodraft-bi11 ]; then
      python3 $B/tools/kl_api.py run --url $URL --api-key-file $KEYF --tag $tag > $L/$tag-kl.txt 2>&1; echo "kl_api run rc=$? $(tail -1 $L/$tag-kl.txt)"
      python3 $B/tools/exact_long.py --url $URL --api-key-file $KEYF --tag $tag --out $L > $L/$tag-long.txt 2>&1; echo "exact_long rc=$?"; tail -n +2 $L/$tag-long.txt
    fi
    [ "$v" != base ] && ssh spark-max "docker logs spark-ergo-r0b 2>&1" | grep "BI decode step shape" | tail -1 | sed "s/.*BI decode/largest BI decode/" | cut -c1-200
    [ "$v" != base ] && { echo "solo-prefill violations: $(ssh spark-max "docker logs spark-ergo-r0b 2>&1" | grep -c "BI solo prefill violated")"; for r in 0 1 2 3; do ssh ${W[$r]} "docker logs $(cn $r) 2>&1" | grep -E "SPARK_ERGO_BI_ATTN: a (target )?decode" | sed "s/^/r$r: /" | cut -c1-300 | head -3; done; }
  fi
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] || echo "SERVER DOWN before stop ($tag); logs: ~/spark-ergo/bi-logs/$tag-rN.log on each node"
  stop; echo "$(date +%T) $tag stopped"; scp -q spark-max:spark-ergo/bi-logs/$tag-r0.log $L/ 2>/dev/null
done
ssh spark-max 'rm -f ~/spark-ergo/mode'
python3 $B/tools/xboot_cmp.py $(ls $L/bi9-1-1.json $L/*bi9*-[12]-[12].json 2>/dev/null | sort -u) 2>/dev/null
echo "PIECES DONE $(date +%T)"
