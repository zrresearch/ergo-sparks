#!/bin/bash
# Wait until spark-max has no tar writer and dirty pages are under 1 GB for 2 minutes in a row.
ok=0
while true; do
  r=$(ssh -o BatchMode=yes spark-max 'echo $(pgrep -c -x tar) $(awk "/^Dirty:/{print \$2}" /proc/meminfo)')
  set -- $r
  if [ "${1:-1}" = 0 ] && [ "${2:-999999999}" -lt 1048576 ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date +%T) tar=$1 dirtyKB=$2 ok=$ok"
  [ $ok -ge 4 ] && { echo "IO QUIET $(date +%T)"; exit 0; }
  sleep 30
done
