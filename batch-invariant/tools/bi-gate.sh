#!/bin/bash
# Batch-invariant spark-ergo, live exact gate through launcher ln-mxk88k7y-6c17e8 (operator go 12-12 ~14:10).
#   bi-gate.sh MODE...   MODE = a mode-file value on spark-max (e.g. bix, nodraft-bix); base = profile as shipped
# Per boot: BI env + startup lines check, exact_diag x2 (pass 1 cold, pass 2 warm cache), api_gates exact, a short
# speed check, solo-prefill violation count; then stop (by launcher) and confirm no container is left.
set -uo pipefail
LN=ln-mxk88k7y-6c17e8; URL=http://10.0.0.11:8000; KEYF=~/.config/spark-ergo/api-key.env
T=~/research/ergo-sparks/tools; B=~/research/ergo-sparks/batch-invariant; L=$B/logs/gate; mkdir -p $L
W=(spark-max spark-dell1 spark-dell3 spark-dell2)
stop() { $T/sm-launcher.sh stop $LN >/dev/null; for i in $(seq 30); do n=0; for h in ${W[@]}; do n=$((n + $(ssh $h 'docker ps -aq --filter name=spark-ergo | wc -l'))); done; [ $n = 0 ] && return 0; sleep 5; done; echo "WARN containers still present"; }
for v in "$@"; do
  echo "===== $(date +%T) mode $v"
  if [ "$v" = base ]; then ssh spark-max 'rm -f ~/spark-ergo/mode'; else ssh spark-max "echo $v > ~/spark-ergo/mode"; fi
  $T/sm-launcher.sh start $LN >/dev/null; t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt 1200 ]; do
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && { ok=1; break; }
    if [ $(( $(date +%s) - t0 )) -gt 60 ]; then bad=""; for r in 0 1 2 3; do s=$(ssh ${W[$r]} "docker inspect -f '{{.State.Status}}' spark-ergo-r$r 2>/dev/null"); [ "$s" = running ] || bad="$bad r$r=$s"; done
      [ -n "$bad" ] && { echo "BOOT FAILED $v:$bad"; for r in 0 1; do ssh ${W[$r]} "docker logs --tail 40 spark-ergo-r$r 2>&1" | cut -c1-300 > $L/$v-bootfail-r$r.txt; done; break; }; fi
    sleep 10
  done
  if [ $ok = 1 ]; then
    echo "$(date +%T) $v healthy after $(( $(date +%s) - t0 )) s; image $(ssh spark-max "docker inspect spark-ergo-r0 --format '{{.Config.Image}}'")"
    echo "env r0: $(ssh spark-max "docker exec spark-ergo-r0 env" | grep -E 'SPARK_ERGO_BI_|INT8_MM|DECODE_RS_MIN|ALLREDUCE_(CAP|DIS)|PREFILL_RS_MIN|FP8_PREFILL_MIN' | sort | tr '\n' ' ')"
    echo "startup: $(ssh spark-max "docker logs spark-ergo-r0 2>&1" | grep -o '\[spark-ergo\] SPARK_ERGO_BI_[A-Z_]*=[^:]*' | sort | uniq -c | tr '\n' ' ')"
    for pass in 1 2; do python3 $T/exact_diag.py --url $URL --api-key-file $KEYF --tag $v-$pass --out $L > $L/$v-$pass.txt 2>&1 || echo "exact_diag $v-$pass rc=$?"; echo "-- exact_diag pass $pass"; tail -n +3 $L/$v-$pass.txt; done
    python3 $T/api_gates.py exact --url $URL --api-key-file $KEYF > $L/$v-exact.txt 2>&1; echo "-- api_gates exact rc=$?"; cat $L/$v-exact.txt
    python3 $T/api_gates.py bench --url $URL --api-key-file $KEYF --streams 1,4 --temps 0 --tokens 256 --reps 2 --prefill 8192 > $L/$v-speed.txt 2>&1
    grep -E "decode|prefill" $L/$v-speed.txt
    echo "solo-prefill violations: $(ssh spark-max "docker logs spark-ergo-r0 2>&1" | grep -c 'BI solo prefill violated'); attn warnings: $(ssh spark-max "docker logs spark-ergo-r0 2>&1" | grep -c 'SPARK_ERGO_BI_ATTN: a decode launch')"
    ssh spark-max "docker logs spark-ergo-r0 2>&1" | grep -iE 'Traceback|Error' | grep -v 'api_key\|401' | tail -5
  fi
  stop; echo "$(date +%T) $v stopped"
done
ssh spark-max 'rm -f ~/spark-ergo/mode'
python3 $B/tools/xboot_cmp.py $(ls $L/*-1.json $L/*-2.json 2>/dev/null | sort) 2>/dev/null
echo "BI GATE DONE $(date +%T)"
