#!/usr/bin/env python3
"""Where and how greedy output changes with concurrency (spark-ergo exact-test diagnosis).

  exact_diag.py --url URL --api-key-file F --tag TAG [--tokens 160] [--out DIR]

Runs the 5 exact-test prompts (tools/api_gates.py EXACT_PROMPTS: T=0, seed 7, 160 tokens, server-default reasoning)
non-streamed with logprobs and token ids, as:
  serialA, serialB          each prompt alone, twice (B sees a warm prefix cache)
  conc2                     prompts in pairs (0,1) (2,3) (4,0')   0' = a second copy of prompt 0
  conc5                     all 5 distinct prompts at once
  same2, same5              2 and 5 identical copies of prompt 0 at once
and reports, per prompt and condition, whether the token ids equal serialA and, if not, the first differing token
index, the top-2 logprob margin of serialA at that position, and the text around the divergence. Saves all replies.
"""
import argparse, json, os, sys, threading, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_gates import EXACT_PROMPTS

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--tag")
ap.add_argument("--tokens", type=int, default=160); ap.add_argument("--out", default="~/research/ergo-sparks/logs/exact-diag")
a = ap.parse_args()
KEY = open(a.api_key_file).read().strip().removeprefix("VLLM_API_KEY=")
H = {"content-type": "application/json", "authorization": f"Bearer {KEY}"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]


def chat(p):
    b = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": a.tokens, "temperature": 0, "seed": 7,
         "logprobs": True, "top_logprobs": 2, "return_tokens_as_token_ids": True}
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), H), timeout=3600))
    m = r["choices"][0]["message"]; lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    toks = [int(t["token"].split(":", 1)[1]) if str(t["token"]).startswith("token_id:") else t["token"] for t in lp]
    margins = [(t["top_logprobs"][0]["logprob"] - t["top_logprobs"][1]["logprob"]) if len(t.get("top_logprobs") or []) > 1 else None for t in lp]
    return {"text": (m.get("reasoning_content") or m.get("reasoning") or "") + "\x1e" + (m.get("content") or ""),
            "tokens": toks, "margins": margins, "n": r["usage"]["completion_tokens"]}


def together(prompts):
    out = [None] * len(prompts)
    def run(i): out[i] = chat(prompts[i])
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in th]; [t.join() for t in th]
    return out


P = EXACT_PROMPTS
R = {"serialA": [chat(p) for p in P], "serialB": [chat(p) for p in P]}
c2 = together([P[0], P[1]]) + together([P[2], P[3]]) + together([P[4], P[0]])
R["conc2"] = c2[:5]; R["conc2_p0copy"] = [c2[5]]
R["conc5"] = together(P)
R["same2"] = together([P[0]] * 2); R["same5"] = together([P[0]] * 5)
os.makedirs(a.out, exist_ok=True); json.dump(R, open(f"{a.out}/{a.tag}.json", "w"))

ref = R["serialA"]
def cmp(i, x):
    s = ref[i]; t1, t2 = s["tokens"], x["tokens"]
    if t1 == t2: return "same"
    k = next((j for j in range(min(len(t1), len(t2))) if t1[j] != t2[j]), min(len(t1), len(t2)))
    mg = s["margins"][k] if k < len(s["margins"]) else None
    return f"DIFF at token {k}/{len(t1)} (serialA top-2 margin {mg:.3f})" if mg is not None else f"DIFF at token {k}/{len(t1)}"
print(f"## exact_diag {a.tag} model={MODEL} tokens={a.tokens} (token ids from logprobs; margin = logprob gap top-1 vs top-2 in serialA)")
print("logprob tokens per reply:", [len(x["tokens"]) for x in ref], "completion_tokens:", [x["n"] for x in ref])
for cond in ["serialB", "conc2", "conc5"]:
    for i in range(5): print(f"{cond:8s} prompt {i}: {cmp(i, R[cond][i])}")
print(f"conc2    prompt 0 (second copy, beside prompt 4): {cmp(0, R['conc2_p0copy'][0])}")
for cond in ["same2", "same5"]:
    rows = [cmp(0, x) for x in R[cond]]
    print(f"{cond:8s} prompt 0 x{len(rows)}: " + "; ".join(rows) + f"; copies identical to each other: {len({tuple(x['tokens']) for x in R[cond]}) == 1}")
