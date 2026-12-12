#!/bin/bash
# spark-ergo exact follow-up (operator go 12-12 ~09:40): one boot per variant through launcher ln-mxk88k7y-6c17e8
# (mode file picks run-rN-<variant>.sh; base = the profile as shipped), each with tools/exact_diag.py twice (pass 1
# warms the prefix cache, pass 2 is the verdict) and a short speed check. No code or image changes: env/flags only.
#   variants.sh VARIANT...
set -uo pipefail
LN=ln-mxk88k7y-6c17e8; URL=http://10.0.0.11:8000; KEYF=~/.config/spark-ergo/api-key.env
T=~/research/ergo-sparks/tools; L=~/research/ergo-sparks/logs/exact-variants; mkdir -p $L
W=(spark-max spark-dell1 spark-dell3 spark-dell2)
stop() { $T/sm-launcher.sh stop $LN >/dev/null; for i in $(seq 30); do n=0; for h in ${W[@]}; do n=$((n + $(ssh $h 'docker ps -aq --filter name=spark-ergo | wc -l'))); done; [ $n = 0 ] && return 0; sleep 5; done; echo "WARN containers still present"; }
for v in "$@"; do
  echo "===== $(date +%T) variant $v"
  if [ "$v" = base ]; then ssh spark-max 'rm -f ~/spark-ergo/mode'; else ssh spark-max "echo $v > ~/spark-ergo/mode"; fi
  $T/sm-launcher.sh start $LN >/dev/null; t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt 900 ]; do
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && { ok=1; break; }
    if [ $(( $(date +%s) - t0 )) -gt 60 ]; then bad=""; for r in 0 1 2 3; do s=$(ssh ${W[$r]} "docker inspect -f '{{.State.Status}}' spark-ergo-r$r 2>/dev/null"); [ "$s" = running ] || bad="$bad r$r=$s"; done
      [ -n "$bad" ] && { echo "BOOT FAILED $v:$bad"; ssh ${W[0]} 'docker logs --tail 15 spark-ergo-r0 2>&1' | cut -c1-250 > $L/$v-bootfail.txt; break; }; fi
    sleep 10
  done
  if [ $ok = 1 ]; then
    echo "$(date +%T) $v healthy after $(( $(date +%s) - t0 )) s; env: $(ssh spark-max "docker exec spark-ergo-r0 env" | grep -E 'VLLM_BATCH_INVARIANT|FP8_GEMV_MAX_M|DECODE_RS_MIN|DECODE_MOE_SM121=|FUSED_MIN_TOKENS|ATTN_SEGMENTS|AUTOTUNE_ROWS' | sort | tr '\n' ' ') pc: $(ssh spark-max "docker inspect spark-ergo-r0 --format '{{json .Args}}'" | grep -o 'no-enable-prefix-caching\|enable-prefix-caching' | head -1)"
    for pass in 1 2; do python3 $T/exact_diag.py --url $URL --api-key-file $KEYF --tag $v-$pass --out $L > $L/$v-$pass.txt 2>&1 || echo "exact_diag $v-$pass rc=$?"; done
    tail -n +3 $L/$v-2.txt
    python3 $T/api_gates.py bench --url $URL --api-key-file $KEYF --streams 1,4 --temps 0 --tokens 256 --reps 2 --prefill 8192 > $L/$v-speed.txt 2>&1
    grep -E "decode|prefill" $L/$v-speed.txt
  elif ! grep -q "BOOT FAILED $v" <<<"$(true)"; then [ $ok = 0 ] && echo "$v: no health within 15 min or boot failed (see $L/$v-bootfail.txt)"; fi
  stop; echo "$(date +%T) $v stopped"
done
ssh spark-max 'rm -f ~/spark-ergo/mode'; echo "VARIANTS DONE $(date +%T)"
