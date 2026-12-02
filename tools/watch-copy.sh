#!/bin/bash
# Watchdog for copy-l0-7.sh: bytes on spark-pny1 must grow every 10 min; exits 0 on COPY-L0-7 DONE, 1 on a stall,
# a sha256 FAILED line, or the job log ending without DONE.
LOG=~/research/ergo-sparks/logs/copy-l0-7.log
last=-1
while true; do
  sleep 600
  b=$(ssh -o ConnectTimeout=20 user@spark-pny1 'du -sb models/ergo-mxfp8-l0-7 2>/dev/null | cut -f1' || echo -1)
  if grep -q "COPY-L0-7 DONE" "$LOG"; then echo "$(date +%H:%M) done: $(grep -c ': OK' $LOG) shards OK"; exit 0; fi
  if grep -q -E "FAILED|No such|Permission denied" "$LOG"; then echo "$(date +%H:%M) ALERT: $(grep -m3 -E 'FAILED|No such|Permission denied' $LOG)"; exit 1; fi
  if ! pgrep -f copy-l0-7.sh >/dev/null; then echo "$(date +%H:%M) ALERT: copy script gone without DONE"; tail -3 "$LOG"; exit 1; fi
  if ! grep -q "verifying" "$LOG" && [ "$b" -le "$last" ]; then echo "$(date +%H:%M) ALERT: no growth in 10 min ($b bytes)"; exit 1; fi
  echo "$(date +%H:%M) $((b/1000000000)) GB"; last=$b
done
