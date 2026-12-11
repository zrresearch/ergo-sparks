#!/bin/bash
# Watch backup-dell2-work.sh: exits on its EXIT line (prints the log tail), or ALERT when the tank copy stops growing
# for 20 min before the copy is done.
L=~/research/ergo-sparks/logs/backup-dell2-work.log; last=-1; still=0
while true; do
  grep -q "^EXIT" $L && { grep -E "copy done|manifests|MANIFEST|FAILED|EXIT" $L; exit 0; }
  if ! grep -q "copy done" $L; then
    b=$(timeout 60 ssh user@10.0.1.5 'du -sb /mnt/tank/models/Amazon/ergo-convert-work-2026-12 | cut -f1' </dev/null 2>/dev/null)
    if [[ -n "$b" && "$b" -gt "$last" ]]; then still=0; last=$b; else still=$((still+1)); fi
    (( still >= 4 )) && { echo "$(date '+%H:%M') ALERT tank copy not growing for 20 min (at $((last/1000000000)) GB)"; exit 1; }
  fi
  sleep 300
done
