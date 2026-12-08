#!/bin/bash
# Watchdog for the full conversion on spark-dell2. Every 10 min: container up, expert lines still arriving (stall = none in
# 20 min), errors / nonfinite in the log, disk free. Prints one line per finished layer (rfn, time) and ALERT lines.
last_layer=""; err_base=${ERR_BASE:-0}  # known error/inf lines (layer 5 expert 206 down: 1)
while true; do
  s=$(ssh -o ConnectTimeout=20 user@spark-dell2 '
    up=$(docker ps --filter name=^ergo-convert$ -q)
    echo "UP ${up:-none}"
    echo "RECENT $(docker logs --since 150m ergo-convert 2>&1 | grep -c "Quantized:")"
    echo "ERR $(docker logs ergo-convert 2>&1 | grep -c -E "Traceback|Error:|Killed|\b(nan|NaN|inf)\b")"
    echo "DISK $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)"
    docker logs ergo-convert 2>&1 | grep -E "^ -- Quantized: layers\.[0-9]+ " | tail -1
    docker logs ergo-convert 2>&1 | grep -E "Estimated remaining" | tail -1
    docker logs ergo-convert 2>&1 | grep -c "All done"' 2>&1)
  up=$(awk '/^UP/{print $2}' <<<"$s"); recent=$(awk '/^RECENT/{print $2}' <<<"$s")
  err=$(awk '/^ERR/{print $2}' <<<"$s"); disk=$(awk '/^DISK/{print $2}' <<<"$s")
  layer=$(grep "Quantized: layers" <<<"$s" | sed -E 's/ +/ /g'); eta=$(grep "Estimated" <<<"$s" | sed 's/^ -- //')
  done_=$(tail -1 <<<"$s")
  if [ "$done_" = "1" ]; then echo "CONVERT FINISHED (All done in log)"; exit 0; fi
  [ -n "$layer" ] && [ "$layer" != "$last_layer" ] && { echo "$(date +%m-%d\ %H:%M) $layer | $eta | disk ${disk}G"; last_layer=$layer; }
  [ "$up" = "none" ] && { echo "ALERT container ergo-convert not running"; exit 1; }
  [ -z "$up" ] && echo "ALERT ssh to spark-dell2 failed: $(head -1 <<<"$s")"
  [ "${recent:-0}" = "0" ] && [ -n "$up" ] && echo "ALERT no Quantized lines in 150 min (stall?)"
  [ "${err:-0}" -gt "$err_base" ] && echo "ALERT $err error/nan/inf lines in log (known: $err_base)"
  [ -n "$disk" ] && [ "$disk" -lt 150 ] && echo "ALERT disk low: ${disk}G"
  sleep 600
done
