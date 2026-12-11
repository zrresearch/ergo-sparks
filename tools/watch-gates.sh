#!/bin/bash
# Watchdog for gate/copy jobs: new lines from logs/gate/*.log matching done/fail patterns, every 30 s free disk on
# the three gate Dells (ALERT < 15 GB) and the coop autotune cache size on each (prints when it changes).
L=~/research/ergo-sparks/logs/gate
declare -A seen; declare -A tsz
while true; do
  for f in $L/*.log; do
    while IFS= read -r line; do k="$f|$line"; [ -z "${seen[$k]:-}" ] && { seen[$k]=1; echo "$(basename $f): ${line:0:220}"; }
    done < <(grep -hE "DONE|DETERMINISTIC|ALL:|Traceback|Error|error|Killed|out of memory|nonfinite [1-9]|ABORT|MISMATCH|free .*need|rc [1-9]" $f 2>/dev/null)
  done
  for h in spark-dell1 spark-dell2 spark-dell3; do
    o=$(ssh -o ConnectTimeout=10 user@$h 'df -BG --output=avail ~ | tail -1 | tr -dc 0-9; echo -n " "; stat -c %s ~/ergo/tune/coop_autotune_v1.bin' 2>/dev/null)
    [ -z "$o" ] && { echo "ALERT $h unreachable"; continue; }
    d=${o% *}; s=${o#* }
    [ "$d" -lt 15 ] && echo "ALERT $h free ${d}G"
    [ "${tsz[$h]:-}" != "$s" ] && { [ -n "${tsz[$h]:-}" ] && echo "$h tune cache ${tsz[$h]} -> $s bytes"; tsz[$h]=$s; }
  done
  sleep 30
done
