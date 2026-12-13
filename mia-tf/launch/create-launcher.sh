#!/bin/bash
# Create the SparkMan launcher for spark-ergo on the 4 Dells (throwaway login, removed on exit). Prints its id.
set -uo pipefail
S=$(mktemp -d); cd /projects/SparkMan
U=claude-tmp-$RANDOM; openssl rand -hex 16 > $S/pw; pnpm -s user:set $U < $S/pw >/dev/null
trap 'cd /projects/SparkMan; pnpm -s user:remove '$U' >/dev/null 2>&1; rm -rf '$S EXIT
curl -fsS -c $S/cj -H 'content-type: application/json' -d "{\"username\":\"$U\",\"password\":\"$(cat $S/pw)\"}" http://127.0.0.1:4100/api/auth/login >/dev/null || { echo "login failed"; exit 1; }
NAME="Ergo 1.1T Mia TensorFold TP4 (v2 2.5bpw mul1, dev)"
existing=$(curl -fsS -b $S/cj http://127.0.0.1:4100/api/fleet/launchers | python3 -c "import json,sys;print(next((l['id'] for l in json.load(sys.stdin) if l['name']=='$NAME'),''))")
[ -n "$existing" ] && { echo "$existing"; exit 0; }
curl -fsS -b $S/cj -H 'content-type: application/json' http://127.0.0.1:4100/api/fleet/launchers -d @- <<'J' | python3 -c "import json,sys;print(json.load(sys.stdin)['id'])"
{"name": "Ergo 1.1T Mia TensorFold TP4 (v2 2.5bpw mul1, dev)", "nodeIds": ["spark-max", "spark-dell1", "spark-dell3", "spark-dell2"], "dir": "~/mia-ergo", "startScript": "sparkman-start.sh", "stopScript": "sparkman-stop.sh", "port": 8000, "sudo": false, "caps": ["tools", "thinking"], "maxOutput": 131072, "contextWindow": 524288, "notes": "Mia AI Lab Ergo 1.1T recipe MiaAI-Lab/Ergo-1.1T-DGX-Sparks @c488d86 (TensorFold ashhart @bf1a2eb2 + 55 patches, image tensorfold-ergo-spark:1e2251bf7376 built from her Dockerfile), pack Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw @c4241de6 (mul1) + Amazon-FMR/Ergo-dspark @dd6ea892, Q5 Hadamard KV, 512K x 4 slots. Ranks spark-max, spark-dell1, spark-dell3, spark-dell2 over fabsw1 (CX-7 port 0), weights over spark-max read-only NFS export. Containment per mia-tf/review-mia-ergo.md: containers as user, HF offline, API on spark-max fleet LAN :8000 WITH an API key (SparkMan probe refused: start/stop only). Never run together with the spark-ergo launcher (same port and nodes)."}
J

