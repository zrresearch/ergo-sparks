#!/bin/bash
# Watchdog for a dgpp world on fabsw1: every 30 s, new ERROR/refusal/plan lines from every rank's log, the HTTP
# health on spark-max, MemAvailable on every rank (ALERT < 1.5 GiB) and spark-dell1 free disk (ALERT < 20 GB).
# Prints only changes; exits on a rank ERROR.
declare -A seen
S=${SINCE:-$(date -u +"%F %T")}   # UTC, as dgpp logs; older lines (earlier boots) are ignored
R0='L=$(ls -td ~/ergo-dgpp/log/deployments/*/ | head -1); grep -hE "ERROR|leaves|model constructed|READY|ready to serve|serving on" $L/serve_r0.log'
RP='L=$(ls -td /tmp/ergo-dgpp-stage/deployments/*/ 2>/dev/null | head -1); grep -hE "ERROR|leaves|model constructed" $L/serve_r*.log 2>/dev/null'
up=""
while true; do
  for h in spark-max spark-dell1 spark-dell3 spark-dell2; do
    c=$R0; [ $h != spark-max ] && c=$RP
    while IFS= read -r line; do
      [ -z "$line" ] && continue; k="$h|$line"
      [ -z "${seen[$k]:-}" ] && { seen[$k]=1; echo "$h: ${line:0:260}"; [[ "$line" == *ERROR* ]] && { echo "ALERT rank error on $h"; exit 1; }; }
    done < <(ssh -o ConnectTimeout=10 user@$h "$c" 2>/dev/null | awk -v s="$S" '($1" "$2) >= s')
    m=$(ssh -o ConnectTimeout=10 user@$h "awk '/MemAvailable/{printf \"%.2f\", \$2/1048576}' /proc/meminfo" 2>/dev/null)
    [ -z "$m" ] && echo "ALERT $h unreachable"
    [ -n "$m" ] && awk -v m=$m 'BEGIN{exit !(m < 1.5)}' && echo "ALERT $h MemAvailable ${m} GiB"
  done
  h=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://10.0.0.11:18080/health)
  [ "$h" != "$up" ] && { echo "$(date +%H:%M) health HTTP $h"; up=$h; }
  d=$(ssh -o ConnectTimeout=10 user@spark-dell1 'df -BG --output=avail / | tail -1 | tr -dc 0-9' 2>/dev/null)
  [ -n "$d" ] && [ "$d" -lt 20 ] && echo "ALERT spark-dell1 free ${d}G"
  sleep 30
done
