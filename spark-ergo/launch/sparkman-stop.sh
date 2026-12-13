#!/usr/bin/env bash
# SparkMan launcher stop: save each rank's container log, then remove spark-ergo-r0..3 on the 4 Dells.
W=(local 10.0.9.11 10.0.9.12 10.0.9.13)
on() { if [[ $1 == local ]]; then bash -c "$2"; else ssh -n -o BatchMode=yes user@$1 "$2"; fi; }
for r in 0 1 2 3; do on ${W[$r]} "mkdir -p ~/spark-ergo/logs; docker logs spark-ergo-r$r > ~/spark-ergo/logs/r$r-\$(date +%Y%m%d-%H%M%S).log 2>&1; docker rm -f spark-ergo-r$r >/dev/null 2>&1 || true"; done
echo stopped
