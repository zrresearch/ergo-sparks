#!/usr/bin/env python3
"""Exact test at the server's maximum concurrency (max_num_seqs = 8) and beyond it (queued admission).

  exact_max.py --url URL --api-key-file F --tag TAG [--out DIR] [--tokens 160]

10 prompts (the 5 exact-test prompts + 5 more), T=0, seed 7, server-default reasoning, token ids from logprobs:
  serial     each prompt alone (the reference)
  conc8      prompts 0-7 at once (8 sequences: with drafts K=7, verify steps of up to 64 rows)
  same8      8 copies of prompt 0 at once
  conc10     all 10 at once (8 run, 2 wait and join while the others decode)
  conc8x2    two rounds of conc8 started 2 s apart (16 requests; admission while 8 decode)
Every reply must equal its prompt's serial reply: token ids and the chosen tokens' logprobs, bit for bit.
"""
import argparse, json, os, sys, threading, time, urllib.request
sys.path.insert(0, "~/research/ergo-sparks/tools")
from api_gates import EXACT_PROMPTS

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--tag")
ap.add_argument("--out", default="~/research/ergo-sparks/batch-invariant/logs/gate"); ap.add_argument("--tokens", type=int, default=160)
a = ap.parse_args()
KEY = open(a.api_key_file).read().strip().removeprefix("VLLM_API_KEY=")
H = {"content-type": "application/json", "authorization": f"Bearer {KEY}"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]
P = list(EXACT_PROMPTS) + [
    "Explain in four sentences why the sky looks blue at noon and red at sunset.",
    "Write a Python function that merges two sorted lists into one sorted list, with a short docstring.",
    "List the first twelve prime numbers, then give their sum.",
    "Summarize the plot of a heist story set on a train, in one paragraph, without naming any real film.",
    "What are three differences between TCP and UDP? Answer as a short bulleted list."]


def chat(i):
    b = {"model": MODEL, "messages": [{"role": "user", "content": P[i]}], "max_tokens": a.tokens, "temperature": 0, "seed": 7,
         "logprobs": True, "top_logprobs": 1, "return_tokens_as_token_ids": True}
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), H), timeout=3600))
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    # token id and its logprob (the float's repr carries its bits), so equal argmax with different logits fails too
    return [(int(str(t["token"]).split(":", 1)[1]) if str(t["token"]).startswith("token_id:") else t["token"], repr(t["logprob"]))
            for t in lp]


def together(ids, stagger=None):
    out = [None] * len(ids)
    th = [threading.Thread(target=lambda k=k: out.__setitem__(k, chat(ids[k]))) for k in range(len(ids))]
    for k, t in enumerate(th):
        if stagger and k == stagger[0]:
            time.sleep(stagger[1])
        t.start()
    [t.join() for t in th]
    return list(zip(ids, out))


ref = {i: chat(i) for i in range(len(P))}
conds = {"conc8": together(list(range(8))), "same8": together([0] * 8), "conc10": together(list(range(10))),
         "conc8x2": together(list(range(8)) + list(range(2, 10)), stagger=(8, 2.0))}
bad = 0; n = 0
print(f"## exact_max {a.tag} model={MODEL} tokens={a.tokens}")
for c, rows in conds.items():
    diffs = []
    for k, (i, toks) in enumerate(rows):
        n += 1
        if toks != ref[i]:
            j = next((q for q in range(min(len(toks), len(ref[i]))) if toks[q] != ref[i][q]), min(len(toks), len(ref[i])))
            diffs.append(f"#{k}(prompt {i})@{j}"); bad += 1
    print(f"{c:8s} {len(rows) - len(diffs)}/{len(rows)} equal to serial" + (f"; DIFF {' '.join(diffs)}" if diffs else ""))
os.makedirs(a.out, exist_ok=True)
json.dump({"ref": ref, "conds": conds}, open(f"{a.out}/{a.tag}-max.json", "w"))
print(f"EXACT_MAX {'PASS' if not bad else 'FAIL'}: {n - bad}/{n} replies equal to serial")
sys.exit(1 if bad else 0)
