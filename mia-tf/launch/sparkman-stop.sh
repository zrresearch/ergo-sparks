#!/usr/bin/env bash
# SparkMan launcher stop: save each rank's log, remove the ergo-spark containers (label-checked, as her stop.sh) on the 4 Dells.
W=(local 10.0.9.11 10.0.9.12 10.0.9.13)
on() { if [[ $1 == local ]]; then bash -c "$2"; else ssh -n -o BatchMode=yes user@$1 "$2"; fi; }
for r in 0 1 2 3; do on ${W[$r]} "mkdir -p ~/mia-ergo/logs; if [ \"\$(docker inspect -f '{{index .Config.Labels \"tf.recipe\"}}' ergo-spark 2>/dev/null)\" = ergo-spark ]; then docker stop -t 30 ergo-spark >/dev/null 2>&1; docker logs --timestamps ergo-spark > ~/mia-ergo/logs/r$r-\$(date +%Y%m%d-%H%M%S).log 2>&1; docker rm -f ergo-spark >/dev/null 2>&1; fi" & done; wait
echo stopped
