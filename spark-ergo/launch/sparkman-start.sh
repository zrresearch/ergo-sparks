#!/usr/bin/env bash
# SparkMan launcher entry (head spark-max): spark-ergo (mjjjjaazing/spark-ergo e3ccaf8 + review conditions, image
# spark-ergo-exl3:d7f8397) serving Mia-AiLab Ergo 2.50 bpw TP4 shards + HBP DSpark 4-bit drafter on the 4 Dells (fabsw1),
# profile tp4-ring-exl3-250. Runs as user, no sudo. API on spark-max's fleet LAN address :8000 with an API key, so
# SparkMan's unauthenticated /v1/models probe is refused: this launcher is for start/stop only (state shows
# starting/failed by design). Ranks: 0 spark-max, 1 spark-dell1 (.100.11), 2 spark-dell3 (.100.12), 3 spark-dell2 (.100.13).
set -euo pipefail
W=(local 10.0.9.11 10.0.9.12 10.0.9.13)
cn() { [ "$1" = 0 ] && echo spark-ergo-r0b || echo spark-ergo-r$1; }   # rank 0 renamed 12-12 18:2x: dockerd on spark-max holds a stale reservation of spark-ergo-r0
on() { if [[ $1 == local ]]; then bash -c "$2"; else ssh -n -o BatchMode=yes user@$1 "$2"; fi; }
for r in 0 1 2 3; do on ${W[$r]} "docker rm -f $(cn $r) >/dev/null 2>&1 || true"; done
# ~/spark-ergo/mode: empty/absent = the profile as shipped (DSpark drafts on); "nodraft" = run-rN-nodraft.sh (diagnosis)
M=$(cat ~/spark-ergo/mode 2>/dev/null || true); S=${M:+-$M}; echo "mode: ${M:-draft}"
for r in 3 2 1 0; do echo "rank $r: $(on ${W[$r]} "bash ~/spark-ergo/run-r$r$S.sh" | cut -c1-12)"; done
echo "started; waiting for /health on rank 0"
for i in $(seq 1 360); do
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://10.0.0.11:8000/health)" = 200 ] && { echo "HEALTHY after $((i*10)) s"; exit 0; }
  for r in 0 1 2 3; do s=$(on ${W[$r]} "docker inspect -f '{{.State.Status}}' $(cn $r) 2>/dev/null"); [ "$s" = running ] || { echo "rank $r container $s"; on ${W[$r]} "docker logs --tail 30 $(cn $r) 2>&1"; exit 1; }; done
  sleep 10
done
echo "not healthy after 60 min"; exit 1
