#!/bin/bash
# Create the SparkMan launcher for spark-ergo on the 4 Dells (throwaway login, removed on exit). Prints its id.
set -uo pipefail
S=$(mktemp -d); cd /projects/SparkMan
U=claude-tmp-$RANDOM; openssl rand -hex 16 > $S/pw; pnpm -s user:set $U < $S/pw >/dev/null
trap 'cd /projects/SparkMan; pnpm -s user:remove '$U' >/dev/null 2>&1; rm -rf '$S EXIT
curl -fsS -c $S/cj -H 'content-type: application/json' -d "{\"username\":\"$U\",\"password\":\"$(cat $S/pw)\"}" http://127.0.0.1:4100/api/auth/login >/dev/null || { echo "login failed"; exit 1; }
NAME="Ergo 1.1T spark-ergo TP4 (Mia 2.50, dev)"
existing=$(curl -fsS -b $S/cj http://127.0.0.1:4100/api/fleet/launchers | python3 -c "import json,sys;print(next((l['id'] for l in json.load(sys.stdin) if l['name']=='$NAME'),''))")
[ -n "$existing" ] && { echo "$existing"; exit 0; }
curl -fsS -b $S/cj -H 'content-type: application/json' http://127.0.0.1:4100/api/fleet/launchers -d @- <<'J' | python3 -c "import json,sys;print(json.load(sys.stdin)['id'])"
{"name":"Ergo 1.1T spark-ergo TP4 (Mia 2.50, dev)","nodeIds":["spark-max","spark-dell1","spark-dell3","spark-dell2"],"dir":"~/spark-ergo","startScript":"sparkman-start.sh","stopScript":"sparkman-stop.sh","port":8000,"sudo":false,"caps":["tools","thinking"],"maxOutput":131072,"contextWindow":524288,"notes":"mjjjjaazing/spark-ergo @e3ccaf8 + review conditions (branch fabsw1-contained d7f8397: sparknet pinned b01f350d, no build isolation), image spark-ergo-exl3:d7f8397 (base vllm/vllm-openai@sha256:76fa1e0c, exllamav3 vcruz305 @10593655 from source). Profile tp4-ring-exl3-250: Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks @0e4091a2 TP4 shards + HawkBearPig/Ergo-dspark-EXL3-4bit @cd22e072 (K=7), FP8 KV 8 GiB/rank, 512K ctx, 8 seqs. Ranks spark-max, spark-dell1, spark-dell3, spark-dell2 over fabsw1 (ring mapped onto the switch, ergo-sparks/spark-ergo/nodes.fabsw1.json). Runs as user, container as user, no HF cache mount, HF offline. API on spark-max fleet LAN :8000 WITH an API key: SparkMan's unauthenticated probe is refused, so this launcher shows starting/failed by design (start/stop only; operator decision 12-11). Served as amazon-ergo-tp4-ring-exl3-250."}
J
