#!/bin/bash
# Watchdog for copy-full-dell2.sh: once copying has started, bytes on spark-dell2 must grow every 10 min; exits 0 on
# COPY-FULL DONE with no FAILED lines, 1 on a stall, a FAILED checksum, or the script ending without DONE.
LOG=~/research/ergo-sparks/logs/copy-full-dell2.log
D=.cache/huggingface/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/badd2eca7a6b08fac13d11766c3b207084f7737c
last=-1; beat=0
while true; do
  sleep 600
  if grep -q "COPY-FULL DONE" "$LOG"; then
    if grep -q FAILED "$LOG"; then echo "$(date +%H:%M) ALERT: $(grep -c FAILED $LOG) shards FAILED sha256"; exit 1; fi
    echo "$(date +%H:%M) done: all shards sha256 OK"; exit 0
  fi
  if ! pgrep -f copy-full-dell2.sh >/dev/null; then echo "$(date +%H:%M) ALERT: copy script gone without DONE"; tail -3 "$LOG"; exit 1; fi
  grep -q " files$" "$LOG" || continue
  b=$(ssh -o ConnectTimeout=20 user@spark-dell2 "du -sbL $D 2>/dev/null | cut -f1" || echo -1)
  if ! grep -q "verifying" "$LOG" && [ "$b" -le "$last" ]; then echo "$(date +%H:%M) ALERT: no growth in 10 min ($b bytes)"; exit 1; fi
  last=$b
  if [ $(( $(date +%s) - beat )) -ge 3600 ]; then echo "$(date +%H:%M) $((b/1000000000)) GB of 1167"; beat=$(date +%s); fi
done
