#!/bin/bash
# v2: growth measured on the whole Amazon/MiaAI hub dirs (hf 2.x keeps data in the hub-level blob store, so the repo dirs do not grow). Watch the Ergo community packs download on storage (dl-ergo-community.sh): HawkBearPig 3.08 (~435 GB) + Mia 2.50 (~390 GB).
# Exits 0 on ALL DONE, 1 on FAILED/verify failure or no growth for 30 min. Prints a line per repo finished and every hour.
L=/mnt/tank/models/logs/dl-ergo-community.log; last=-1; still=0; beat=0; seen=""
while true; do
  out=$(timeout 60 ssh -o BatchMode=yes user@10.0.1.5 "du -sb /mnt/tank/models/Amazon/hub /mnt/tank/models/MiaAI/hub 2>/dev/null | awk '{s+=\$1} END{print s+0}'; grep -E '^(ALL DONE|FAILED|done |retry )' $L | tr '\n' '|'; echo; tail -c 3000 $L | tr '\r' '\n' | grep -c -i -E 'error|mismatch|missing'" </dev/null 2>/dev/null)
  b=$(sed -n 1p <<<"$out"); ev=$(sed -n 2p <<<"$out"); errs=$(sed -n 3p <<<"$out")
  [[ "$ev" != "$seen" && -n "$ev" ]] && { echo "$(date '+%m-%d %H:%M') events: $ev"; seen=$ev; }
  [[ "$ev" == *"ALL DONE"* ]] && { echo "$(date '+%m-%d %H:%M') ALL DONE: $((b/1000000000)) GB"; exit 0; }
  [[ "$ev" == *"FAILED"* ]] && { echo "$(date '+%m-%d %H:%M') ALERT download FAILED"; exit 1; }
  [[ "${errs:-0}" -gt 0 ]] && echo "$(date '+%m-%d %H:%M') ALERT error/mismatch/missing text in log tail"
  if [[ -n "$b" && "$b" -gt "$last" ]]; then still=0; else still=$((still+1)); fi
  (( still >= 6 )) && { echo "$(date '+%m-%d %H:%M') ALERT no growth in 30 min (at $((b/1000000000)) GB)"; exit 1; }
  (( beat % 12 == 0 )) && echo "$(date '+%m-%d %H:%M') $((b/1000000000)) GB in Amazon+MiaAI hubs"
  last=${b:-$last}; beat=$((beat+1)); sleep 300
done
