#!/usr/bin/env python3
"""Fidelity gate through the API, for two builds of the same pack (spark-ergo as shipped vs batch-invariant).

  kl_api.py run --url URL --api-key-file F --tag TAG --out DIR [--ids heldout-ids.json]
  kl_api.py cmp A.json B.json          (A = reference build, e.g. the shipped spark-ergo)

run, scored with the server's own logprobs (top 20, the vLLM cap):
  prompt   the 8 held-out passages of the offline KL gate (the exact 513 token ids of ref-heldout.pt), sent as token
           ids with max_tokens 1 and prompt_logprobs 20: per position the top-20 logprobs and the true next token's
           logprob (4,096 scored positions, the same as the offline table: ppl there is MXFP8 ref 6.2871, Mia 6.2988)
  decode   10 chat prompts, T=0, 192 tokens, logprobs 20; once one at a time (serial) and once all 10 at once (conc)
cmp:
  prompt   top-20 KL(A || B) per position (A's top 20 + one tail bucket; a token missing from B's top 20 gets B's
           20th logprob, an upper bound on its probability), top-1 agreement, ppl of both on the true tokens,
           and whether the arrays are bit-identical (use it on two runs of one build for the determinism pair)
  decode   per prompt and mode: shared token prefix length, then top-20 KL(A || B) over the shared positions
"""
import argparse, json, math, os, sys, threading, urllib.request

sys.path.insert(0, "~/research/ergo-sparks/tools")
EXTRA = [
    "Explain in four sentences why the sky looks blue at noon and red at sunset.",
    "Write a Python function that merges two sorted lists into one sorted list, with a short docstring.",
    "List the first twelve prime numbers, then give their sum.",
    "Summarize the plot of a heist story set on a train, in one paragraph, without naming any real film.",
    "What are three differences between TCP and UDP? Answer as a short bulleted list.",
]


def hdr(keyfile):
    key = open(keyfile).read().strip().removeprefix("VLLM_API_KEY=")
    return {"content-type": "application/json", "authorization": f"Bearer {key}"}


def post(url, body, H):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), H), timeout=3600))


def run(a):
    from api_gates import EXACT_PROMPTS
    H = hdr(a.api_key_file)
    model = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]
    ids = json.load(open(a.ids))["ids"]
    out = {"tag": a.tag, "prompt": [], "decode": {}}
    for seq in ids:
        r = post(a.url + "/v1/completions", {"model": model, "prompt": seq, "max_tokens": 1, "temperature": 0,
                                             "prompt_logprobs": 20}, H)
        pl = r["choices"][0]["prompt_logprobs"]
        rows = []
        for pos in range(1, len(seq)):
            d = pl[pos] or {}
            top = sorted(((int(k), v["logprob"]) for k, v in d.items() if v.get("rank", 99) <= 20), key=lambda t: -t[1])[:20]
            true = d.get(str(seq[pos]), {}).get("logprob")
            rows.append({"top": top, "true": true})
        out["prompt"].append(rows)
        print(f"prompt seq {len(out['prompt'])}/{len(ids)} done", flush=True)
    prompts = list(EXACT_PROMPTS) + EXTRA

    def chat(p):
        r = post(a.url + "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": p}],
                 "max_tokens": a.tokens, "temperature": 0, "seed": 7, "logprobs": True, "top_logprobs": 20,
                 "return_tokens_as_token_ids": True}, H)
        lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
        tid = lambda s: int(str(s).split(":", 1)[1]) if str(s).startswith("token_id:") else s
        return [{"tok": tid(t["token"]), "top": [(tid(x["token"]), x["logprob"]) for x in t["top_logprobs"]]} for t in lp]

    out["decode"]["serial"] = [chat(p) for p in prompts]
    res = [None] * len(prompts)
    th = [threading.Thread(target=lambda i=i: res.__setitem__(i, chat(prompts[i]))) for i in range(len(prompts))]
    [t.start() for t in th]; [t.join() for t in th]
    out["decode"]["conc"] = res
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(f"{a.out}/{a.tag}.json", "w"))
    print(f"saved {a.out}/{a.tag}.json")


def kl_top(pa, pb):
    """top-20 KL(A||B): A's top tokens + a tail bucket; tokens missing from B get B's lowest listed logprob."""
    if not pa or not pb:
        return None
    db = dict(pb); floor = min(db.values())
    ps = [math.exp(l) for _, l in pa]; qs = [math.exp(db.get(t, floor)) for t, _ in pa]
    kl = sum(p * (math.log(p) - math.log(q)) for p, q in zip(ps, qs) if p > 0)
    pt, qt = max(1 - sum(ps), 1e-12), max(1 - sum(qs), 1e-12)
    return max(kl + pt * (math.log(pt) - math.log(qt)), 0.0)


def stats(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return "n=0"
    return f"mean {sum(xs) / len(xs):.5f} median {xs[len(xs) // 2]:.5f} p99 {xs[min(len(xs) - 1, int(0.99 * len(xs)))]:.4f} n={len(xs)}"


def cmp(a):
    A, B = json.load(open(a.files[0])), json.load(open(a.files[1]))
    print(f"## kl_api cmp A={A['tag']} B={B['tag']}")
    kls, agree, n, nll_a, nll_b, same = [], 0, 0, [], [], True
    for ra, rb in zip(A["prompt"], B["prompt"]):
        for x, y in zip(ra, rb):
            same &= x == y
            kls.append(kl_top(x["top"], y["top"]))
            if x["top"] and y["top"]:
                n += 1; agree += x["top"][0][0] == y["top"][0][0]
            if x["true"] is not None: nll_a.append(-x["true"])
            if y["true"] is not None: nll_b.append(-y["true"])
    ppl = lambda v: math.exp(sum(v) / len(v)) if v else float("nan")
    print(f"prompt (held-out passages): bit-identical {same}; top-20 KL(A||B) {stats(kls)}; top-1 agree {100 * agree / max(n, 1):.2f} % "
          f"({n}); ppl A {ppl(nll_a):.4f} ({len(nll_a)}) B {ppl(nll_b):.4f} ({len(nll_b)})")
    for mode in ("serial", "conc"):
        da, db = A["decode"][mode], B["decode"][mode]
        shared, kl, eq = [], [], 0
        for x, y in zip(da, db):
            k = next((i for i in range(min(len(x), len(y))) if x[i]["tok"] != y[i]["tok"]), min(len(x), len(y)))
            eq += [t["tok"] for t in x] == [t["tok"] for t in y]
            shared.append(f"{k}/{len(x)}")
            kl += [kl_top(x[i]["top"], y[i]["top"]) for i in range(k)]
        print(f"decode {mode:6s}: {eq}/{len(da)} replies token-equal; shared prefix {' '.join(shared)}; top-20 KL over shared positions {stats(kl)}")
    xa, xb = A["decode"]["serial"], A["decode"]["conc"]
    print(f"A serial vs A conc: {sum([t['tok'] for t in x] == [t['tok'] for t in y] for x, y in zip(xa, xb))}/{len(xa)} token-equal; "
          f"B serial vs B conc: {sum([t['tok'] for t in x] == [t['tok'] for t in y] for x, y in zip(B['decode']['serial'], B['decode']['conc']))}/{len(xa)}")


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["run", "cmp"]); ap.add_argument("files", nargs="*")
ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--tag")
ap.add_argument("--out", default="~/research/ergo-sparks/batch-invariant/logs/kl")
ap.add_argument("--ids", default="~/research/ergo-sparks/batch-invariant/logs/kl/heldout-ids.json")
ap.add_argument("--tokens", type=int, default=192)
a = ap.parse_args()
run(a) if a.cmd == "run" else cmp(a)
