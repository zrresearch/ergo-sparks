#!/usr/bin/env python3
"""No-code check on a TensorFold Ergo server: the same request sent alone N times in a row.

For each of the first P prompts, N serial requests with drafts off ({"draft": false}) and N with drafts on, temperature 0,
one at a time. Prints the number of distinct replies per prompt and mode, and where the first difference falls.
One distinct reply everywhere = the one-stream path is run-to-run deterministic without code changes.
"""
import argparse, json, sys, urllib.request
sys.path.insert(0, "~/research/ergo-sparks/tools")
from api_gates import EXACT_PROMPTS

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--prompts", type=int, default=3); ap.add_argument("--tokens", type=int, default=160)
a = ap.parse_args()
KEY = open(a.api_key_file).read().strip().split("=", 1)[-1]
H = {"content-type": "application/json", "authorization": f"Bearer {KEY}"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]


def chat(p, draft):
    b = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": a.tokens, "temperature": 0, "seed": 7, "draft": draft}
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), H), timeout=3600))
    m = r["choices"][0]["message"]
    return (m.get("reasoning_content") or m.get("reasoning") or "") + "\x1e" + (m.get("content") or "")


bad = 0
for draft in (False, True):
    for i, p in enumerate(EXACT_PROMPTS[:a.prompts]):
        outs = [chat(p, draft) for _ in range(a.n)]
        d = sorted(set(outs), key=outs.index)
        first = min((next((k for k, (x, y) in enumerate(zip(o, d[0])) if x != y), min(len(o), len(d[0]))) for o in d[1:]), default=None)
        print(f"drafts {'on ' if draft else 'off'} prompt {i}: {len(d)} distinct of {a.n}" + (f" (first difference at char {first})" if first is not None else ""), flush=True)
        bad += len(d) > 1
print(f"NOCODE {'PASS' if bad == 0 else 'FAIL'}: {bad} prompt/mode cells with more than one reply")
