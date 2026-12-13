#!/usr/bin/env python3
"""Exact test for long prompts (several 8192-token chunks): cold vs cached prefix, prompts sharing a prefix, and a long
prefill running beside decodes. Greedy, T=0, seed 7, 96 tokens, reasoning off, token ids from logprobs.

  exact_long.py --url URL --api-key-file F --tag TAG [--out DIR] [--chars 70000]

Prompts: one WikiText-2 haystack prefix (~--chars characters, ~19K tokens) + one of 3 questions (L0, L1, L2), plus
3 short prompts (S0-S2). Order (a fresh server holds none of them):
  1 L1 alone              cold
  2 L0 alone              shares L1's prefix: chunk-aligned hit
  3 L1 alone              full hit (minus the tail)
  4 L2 beside S0,S1,S2    L2 shares the prefix; its prompt runs while 3 short requests decode
  5 L0,L1,L2 together     three long prompts at once
  6 S0,S1,S2 alone        serial short references
Every reply of a prompt must equal that prompt's first reply.
"""
import argparse, json, os, sys, threading, urllib.request

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--tag")
ap.add_argument("--out", default="~/research/ergo-sparks/batch-invariant/logs/gate"); ap.add_argument("--chars", type=int, default=70000)
ap.add_argument("--tokens", type=int, default=96)
ap.add_argument("--no-logprobs", action="store_true", help="servers without logprobs: compare reply text + completion token count")
a = ap.parse_args()
KEY = open(a.api_key_file).read().strip().removeprefix("VLLM_API_KEY=")
H = {"content-type": "application/json", "authorization": f"Bearer {KEY}"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]
hay = open("~/research/ergo-sparks/reference/needle/wikitext2-test.txt", encoding="utf-8").read()[20000:20000 + a.chars]
Q = ["In two sentences, what is the text above mostly about?",
     "Name three proper nouns that appear in the text above.",
     "Quote the first complete sentence of the text above."]
P = {f"L{i}": hay + "\n\n" + q for i, q in enumerate(Q)}
P.update({"S0": "Count from one to twenty in words, separated by commas.",
          "S1": "Write a haiku about a lighthouse in winter.",
          "S2": "Give a one-paragraph explanation of what a hash table is."})


def chat(name):
    b = {"model": MODEL, "messages": [{"role": "user", "content": P[name]}], "max_tokens": a.tokens, "temperature": 0,
         "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
    if not a.no_logprobs:
        b.update({"logprobs": True, "top_logprobs": 1, "return_tokens_as_token_ids": True})
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), H), timeout=3600))
    u = r["usage"]
    if a.no_logprobs:
        m = r["choices"][0]["message"]
        txt = (m.get("reasoning_content") or m.get("reasoning") or "") + "\x1e" + (m.get("content") or "")
        return {"tokens": [txt, u["completion_tokens"]], "prompt": u["prompt_tokens"],
                "cached": ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    toks = [int(str(t["token"]).split(":", 1)[1]) if str(t["token"]).startswith("token_id:") else t["token"] for t in lp]
    u = r["usage"]
    return {"tokens": toks, "prompt": u["prompt_tokens"], "cached": ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}


def together(names):
    out = {}
    th = [threading.Thread(target=lambda n=n: out.__setitem__(n, chat(n))) for n in names]
    [t.start() for t in th]; [t.join() for t in th]
    return [(n, out[n]) for n in names]


steps = [("1 cold", [("L1", chat("L1"))]), ("2 shared prefix", [("L0", chat("L0"))]), ("3 full hit", [("L1", chat("L1"))]),
         ("4 beside decodes", together(["S0", "L2", "S1", "S2"])), ("5 three long", together(["L0", "L1", "L2"])),
         ("6 short serial", [(n, chat(n)) for n in ["S0", "S1", "S2"]])]
first, bad, log = {}, 0, []
for step, rows in steps:
    for n, r in rows:
        if n not in first:
            first[n] = r; verdict = "first"
        else:
            t1, t2 = first[n]["tokens"], r["tokens"]
            if t1 == t2: verdict = "same"
            else:
                bad += 1; k = next((j for j in range(min(len(t1), len(t2))) if t1[j] != t2[j]), min(len(t1), len(t2)))
                verdict = (f"DIFF at char {next((j for j in range(min(len(t1[0]), len(t2[0]))) if t1[0][j] != t2[0][j]), -1)}"
                           if a.no_logprobs else f"DIFF at token {k}/{len(t1)}")
        log.append(f"{step:17s} {n}: prompt {r['prompt']} cached {r['cached']} -> {verdict}")
os.makedirs(a.out, exist_ok=True)
json.dump({"steps": [(s, rows) for s, rows in steps]}, open(f"{a.out}/{a.tag}-long.json", "w"))
print(f"## exact_long {a.tag} model={MODEL} tokens={a.tokens}")
print("\n".join(log))
print(f"EXACT_LONG {'PASS' if bad == 0 else 'FAIL'}: {bad} repeat(s) differ")
sys.exit(1 if bad else 0)
