#!/bin/bash
# spark-ergo baseline on the 4 Dells: start the SparkMan launcher (start/stop only: the API needs a key, so SparkMan's
# probe is refused and its state shows starting/failed by design), wait for rank 0's unauthenticated /health, greedy
# coherence, then the same speed suite + API gates as dgpp (tools/api-suite.sh: bench, long decode, exact, reuse,
# prose needle at 136K) with the key read from a file. Leaves the server UP for inspection; stop is a separate step.
#   run-baseline.sh TAG
set -uo pipefail
TAG=${1:-spark-ergo-mia250}; LN=ln-mxk88k7y-6c17e8; URL=http://10.0.0.11:8000; KEYF=~/.config/spark-ergo/api-key.env
T=~/research/ergo-sparks/tools
echo "[$(date +%T)] start launcher $LN: $($T/sm-launcher.sh start $LN)"
ok=0
for i in $(seq 1 360); do
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && { ok=1; echo "[$(date +%T)] /health 200 after $((i*10)) s"; break; }
  if [ $((i % 6)) = 0 ]; then
    bad=$(for p in "spark-max 0" "spark-dell1 1" "spark-dell3 2" "spark-dell2 3"; do set -- $p; s=$(ssh -o ConnectTimeout=10 $1 "docker inspect -f '{{.State.Status}}' spark-ergo-r$2 2>/dev/null"); [ "$s" = running ] || echo "$1:r$2=$s"; done)
    [ -n "$bad" ] && [ $i -gt 12 ] && { echo "[$(date +%T)] CONTAINER NOT RUNNING: $bad"; for p in "spark-max 0" "spark-dell1 1" "spark-dell3 2" "spark-dell2 3"; do set -- $p; echo "--- $1 r$2"; ssh $1 "docker logs --tail 25 spark-ergo-r$2 2>&1" | cut -c1-300; done; echo "BASELINE FAILED start"; exit 1; }
  fi
  sleep 10
done
[ $ok = 1 ] || { echo "BASELINE FAILED: no /health after 60 min"; exit 1; }
echo "== greedy coherence"
python3 - "$URL" "$KEYF" <<'PY' || { echo "BASELINE FAILED coherence"; exit 1; }
import json, sys, urllib.request
url, keyf = sys.argv[1], sys.argv[2]
key = open(keyf).read().strip().removeprefix("VLLM_API_KEY=")
H = {"content-type": "application/json", "authorization": f"Bearer {key}"}
m = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]
print("model", m); ok = True
for q, want in [("What is 17*23? Answer with just the number.", "391"), ("What is the capital of Australia? One word.", "Canberra"),
                ("Write two sentences about why the sky is blue.", None)]:
    b = {"model": m, "messages": [{"role": "user", "content": q}], "max_tokens": 400, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), H), timeout=900))
    a = r["choices"][0]["message"].get("content") or ""
    print(f"Q: {q}\nA: {a.strip()[:500]}\n(completion tokens {r['usage']['completion_tokens']})\n")
    if (want and want not in a) or not a.strip(): ok = False
sys.exit(0 if ok else 1)
PY
echo "== suite"
API_KEY_FILE=$KEYF $T/api-suite.sh $TAG $URL 170000
echo "BASELINE DONE $(date +%T)"
