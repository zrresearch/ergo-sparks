#!/bin/bash
# Watch the Ergo library download on storage (dl-ergo.sh). Exits 0 on ALL DONE, 1 on FAILED or no growth for 30 min.
L=/mnt/tank/models/logs/dl-ergo.log; last=-1; still=0; beat=0
while true; do
  out=$(timeout 60 ssh -o BatchMode=yes user@storage "du -sb /mnt/tank/models/Amazon | cut -f1; grep -c -E '^(ALL DONE|FAILED)' $L; grep -m1 -E '^(ALL DONE|FAILED)' $L" </dev/null 2>/dev/null)
  b=$(sed -n 1p <<<"$out"); end=$(sed -n 3p <<<"$out")
  [[ "$end" == "ALL DONE" ]] && { echo "$(date +%H:%M) ALL DONE: $((b/1000000000)) GB, checksums verified"; exit 0; }
  [[ "$end" == "FAILED" ]] && { echo "$(date +%H:%M) ALERT download FAILED"; timeout 30 ssh user@storage "tail -c 1500 $L" </dev/null | tr '\r' '\n' | tail -8; exit 1; }
  if [[ -n "$b" && "$b" -gt "$last" ]]; then still=0; else still=$((still+1)); fi
  (( still >= 6 )) && { echo "$(date +%H:%M) ALERT no growth in 30 min (at $((b/1000000000)) GB)"; exit 1; }
  (( beat % 12 == 0 )) && echo "$(date +%H:%M) $((b/1000000000)) GB of ~1,177"
  last=${b:-$last}; beat=$((beat+1)); sleep 300
done
