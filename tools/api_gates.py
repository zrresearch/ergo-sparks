#!/usr/bin/env python3
"""API-level gates and the Phase 0 speed suite for any OpenAI-compatible server (standard library only).

  api_gates.py bench  --url URL [--model M] [--streams 1,2,4] [--temps 0,0.7] [--tokens 256] [--reps 3]
                      [--prefill 2048,8192,32768]
  api_gates.py exact  --url URL [--model M] [--tokens 160] [--no-draft-field draft]
  api_gates.py reuse  --url URL [--model M] [--size 30000] [--turns 4] [--min-reuse 0.9]
  api_gates.py needle --url URL [--model M] [--size 24000] [--depth 0.6] [--thinking off|low] [--needle-tokens N]
                      [--haystack FILE] [--save reply.json]
                      [--legacy-needle [--size 200000] [--reasoning-effort low]]   (the pre-2026-12-11 form)
  api_gates.py longdecode --url URL [--model M] [--size 32768] [--tokens 256] [--reps 3]
  (ergo-sparks copy of the playbook template: + longdecode, + --api-key for servers that require one)

bench: decode tok/s per workload (prose / code / count: drafting acceptance differs a lot between them), per stream
count and temperature, distinct prompts per stream; cold prefill tok/s and TTFT with a random nonce first so nothing
comes from the prompt cache; greedy token sha of each workload (coherence). Prints one block for BENCHMARK-LOG.md.
exact: the same greedy requests serial, with drafting off (if the server takes a per-request field) and concurrent;
replies must be identical. reuse: follow-up turns must resume >= min-reuse of the prompt from the cache.
needle: a passphrase sentence at --depth in --size prompt tokens of natural prose (WikiText-2 test, built by
needle_haystack.py; size measured on the server) must appear in the reply's content, reasoning off.
Exit codes: 0 pass, 1 fail, 2 could not run, 3 ran but unverifiable (never reported as a pass).
"""
import argparse, hashlib, json, random, statistics, sys, threading, time, urllib.request

WORKLOADS = {
    "prose": "Write a long, detailed essay about the history of bridges, with many specific examples.",
    "code": "Write a complete Python module implementing an LRU cache, a trie and a binary heap, with docstrings and tests.",
    "count": "Count from 1 to 400, one number per line, nothing else.",
}


API_KEY = ""


def post(url, body, stream=False, timeout=7200):
    h = {"content-type": "application/json"}
    if API_KEY:
        h["authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(url, json.dumps(body).encode(), h)
    return urllib.request.urlopen(req, timeout=timeout)


def chat(a, content, max_tokens, temperature=0.0, seed=7, extra=None, parts=None):
    """streamed chat; returns text, completion tokens, ttft s, decode tok/s (first to last token).
    parts: optional dict, filled with the reply's "content" and "reasoning" separately"""
    body = {"model": a.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    body.update(getattr(a, "extra_json", None) or {})  # --extra: e.g. {"top_k": 20} for a recipe's sampling setting
    body.update(extra or {})
    t0 = time.time(); first = last = None; text = []; usage = {}
    with post(a.url + "/v1/chat/completions", body, True) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if parts is not None:
                    parts["content"] = parts.get("content", "") + (d.get("content") or "")
                    parts["reasoning"] = parts.get("reasoning", "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    now = time.time(); first = first or now; last = now; text.append(piece)
    n = usage.get("completion_tokens") or len(text)
    tps = (n - 1) / (last - first) if first and last and last > first else 0.0
    return "".join(text), n, (first or time.time()) - t0, tps, usage


def model_id(a):
    if a.model:
        return a.model
    req = urllib.request.Request(a.url + "/v1/models", headers={"authorization": f"Bearer {API_KEY}"} if API_KEY else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["data"][0]["id"]


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()[:12]


def filler(n_tokens, seed):
    rng = random.Random(seed)
    words = "river stone market window garden letter engine valley winter harbor signal candle".split()
    return " ".join(rng.choice(words) for _ in range(int(n_tokens * 0.8)))


def bench(a):
    out = [f"## bench {time.strftime('%Y-%m-%d %H:%M')} model={a.model} url={a.url} tokens={a.tokens} reps={a.reps}"]
    for w, p in WORKLOADS.items():
        out.append(f"coherence {w}: sha {sha(chat(a, p, a.tokens)[0])}")
    for temp in [float(x) for x in a.temps.split(",")]:
        for w, p in WORKLOADS.items():
            for s in [int(x) for x in a.streams.split(",")]:
                tot = []
                for rep in range(a.reps):
                    res = [None] * s
                    def run(i):
                        res[i] = chat(a, f"{p} (variant {i})", a.tokens, temp, seed=100 * rep + i)[3]
                    th = [threading.Thread(target=run, args=(i,)) for i in range(s)]
                    [t.start() for t in th]; [t.join() for t in th]
                    tot.append(sum(res))
                out.append(f"decode T={temp} {w:5s} x{s}: {statistics.median(tot):7.2f} tok/s total "
                           f"({statistics.median(tot) / s:6.2f}/stream, reps {', '.join(f'{x:.1f}' for x in tot)})")
    for size in [int(x) for x in a.prefill.split(",") if x]:
        rows = []
        for rep in range(a.reps):
            nonce = f"[{random.getrandbits(64):016x}] "
            _, _, ttft, _, usage = chat(a, nonce + filler(size, rep) + "\nSummarize the text above in one line.", 16)
            pt = usage.get("prompt_tokens") or size
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            rows.append(((pt - cached) / ttft, ttft, pt, cached))
        m = statistics.median(r[0] for r in rows)
        out.append(f"prefill {size}: {m:8.1f} tok/s, ttft {statistics.median(r[1] for r in rows):.2f} s "
                   f"(prompt {rows[0][2]}, cached {rows[0][3]})")
    print("\n".join(out))
    return 0


EXACT_PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain in four sentences why the sky is blue during the day and red at sunset.",
    "List the first twelve prime numbers, then give their sum and show the addition.",
    "Translate into French: 'The old bridge was repaired before the winter storms came to the valley.'",
    "Write a short JSON object describing a library book with title, author, year and three subject tags.",
]


def exact(a):
    serial = [chat(a, p, a.tokens)[0] for p in EXACT_PROMPTS]
    nodraft = [chat(a, p, a.tokens, extra={a.no_draft_field: False})[0] for p in EXACT_PROMPTS] \
        if a.no_draft_field else None
    conc = [None] * len(EXACT_PROMPTS)
    def run(i):
        conc[i] = chat(a, EXACT_PROMPTS[i], a.tokens)[0]
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(EXACT_PROMPTS))]
    [t.start() for t in th]; [t.join() for t in th]
    bad = 0
    for i, s in enumerate(serial):
        nd = nodraft[i] if nodraft else None
        row = f"prompt {i}: serial {sha(s)}  nodraft {sha(nd) if nd is not None else '-':12s}  conc {sha(conc[i])}"
        diff = (nd is not None and nd != s) or conc[i] != s
        bad += diff
        print(row + ("  DIFFERS" if diff else ""))
    if bad:
        print(f"FAIL: {bad} prompt(s) differ"); return 1
    if not nodraft:
        print("PASS (concurrency); drafting check UNCHECKED: no --no-draft-field"); return 3
    print("PASS"); return 0


def reuse(a):
    system = filler(a.size, 99)
    msgs = [{"role": "user", "content": system + "\n\nWhat is the third word above?"}]
    ok = True
    for turn in range(a.turns + 1):
        body = {"model": a.model, "messages": msgs, "max_tokens": 32, "temperature": 0}
        t0 = time.time()
        with post(a.url + "/v1/chat/completions", body) as r:
            j = json.load(r)
        u = j.get("usage") or {}
        pt = u.get("prompt_tokens") or 0
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        share = (cached or 0) / pt if pt else 0
        print(f"turn {turn}: prompt {pt}, cached {cached}, share {share:.2f}, wall {time.time() - t0:.1f} s")
        if turn and cached is None:
            print("UNCHECKED: server reports no cached-token count"); return 3
        if turn and share < a.min_reuse:
            ok = False
        msgs += [j["choices"][0]["message"], {"role": "user", "content": f"Now the word number {turn + 4}?"}]
    print("PASS" if ok else "FAIL"); return 0 if ok else 1


HAYSTACK = "~/research/ergo-sparks/reference/needle/wikitext2-test.txt"  # tools/needle_haystack.py builds it
NEEDLE_Q = "What is the secret passphrase for the archive, as stated in the text above? Reply with the passphrase only."


def needle_legacy(a):
    """the pre-2026-12-11 needle, kept so earlier results reproduce: random-word filler of int(0.8 * size) words
    (size 30000, the old shared default, meant 200000), 'Remember: the passphrase is ...' at a character depth, server
    reasoning unless --reasoning-effort, graded on content + reasoning. Its filler reads as a puzzle to Ergo."""
    if a.size is None or a.size == 30000:
        a.size = 200000
    phrase = f"the passphrase is {random.Random(7).getrandbits(40):010x}"
    body = filler(a.size, 7); cut = int(len(body) * a.depth)
    text = body[:cut] + f" Remember: {phrase}. " + body[cut:]
    extra = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else None
    reply, n, ttft, _, usage = chat(a, text + "\n\nWhat is the passphrase? Answer with it only.", a.needle_tokens or 64,
                                    extra=extra)
    found = phrase.split()[-1] in reply
    print(f"needle (legacy) size {usage.get('prompt_tokens')} depth {a.depth}: ttft {ttft:.1f} s, found {found} "
          f"(max_tokens {a.needle_tokens or 64}, reasoning_effort {a.reasoning_effort or 'server default'}, {n} tokens out)")
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"form": "legacy", "phrase": phrase, "size": a.size, "depth": a.depth, "usage": usage,
                       "reply": reply}, f, indent=1)
    return 0 if found else 1


def token_rate(a, paras):
    """prompt tokens per haystack character and the fixed overhead (template + question), measured on the server
    from two prompts cut from the END of the haystack (never part of a needle prompt up to ~150K tokens)"""
    tail = "\n\n".join(paras[-60:]); small = tail[-8000:]
    def pt(t):
        return chat(a, t + "\n\n" + NEEDLE_Q, 1, extra={"chat_template_kwargs": {"enable_thinking": False}})[4]["prompt_tokens"]
    big_t, small_t = pt(tail), pt(small)
    rate = (big_t - small_t) / (len(tail) - len(small))
    return rate, small_t - rate * len(small)


def needle(a):
    """natural-prose needle: WikiText-2 test paragraphs up to --size prompt tokens (measured, not estimated), one
    needle sentence inserted between paragraphs at --depth, a direct question, reasoning off (Ergo's template switch
    enable_thinking=false) or --thinking low (reasoning_effort low); found = the passphrase in the reply's content."""
    if a.legacy_needle:
        return needle_legacy(a)
    size = a.size or 24000
    code = f"{random.Random(f'needle-{size}-{a.depth}').getrandbits(40):010x}"
    sentence = f"The secret passphrase for the archive is {code}."
    paras = open(a.haystack, encoding="utf-8").read().split("\n\n")
    rate, overhead = token_rate(a, paras)
    budget = (size - overhead - len(sentence) * rate) / rate  # haystack characters for the target prompt size
    if sum(len(p) + 2 for p in paras[:-60]) < budget:
        print(f"haystack too short for {size} tokens", file=sys.stderr); return 2
    body, n = [], 0
    for p in paras:
        if n + len(p) + 2 > budget:
            break
        body.append(p); n += len(p) + 2
    k = min(range(len(body) + 1), key=lambda i: abs(sum(len(p) + 2 for p in body[:i]) - a.depth * n))
    doc = "\n\n".join(body[:k] + [sentence] + body[k:])
    if a.thinking == "off":
        extra, max_tokens = {"chat_template_kwargs": {"enable_thinking": False}}, a.needle_tokens or 256
    else:
        extra, max_tokens = {"reasoning_effort": a.thinking}, a.needle_tokens or 2048
    parts = {}
    _, ntok, ttft, _, usage = chat(a, doc + "\n\n" + NEEDLE_Q, max_tokens, extra=extra, parts=parts)
    content, reasoning = parts.get("content", ""), parts.get("reasoning", "")
    found = code in content
    pt = usage.get("prompt_tokens")
    print(f"needle size {pt} (target {size}) depth {a.depth} (paragraph {k} of {len(body)}): ttft {ttft:.1f} s, "
          f"found {found} (thinking {a.thinking}, max_tokens {max_tokens}, {ntok} tokens out; "
          f"in reasoning {code in reasoning}; reply {content.strip()[:80]!r})")
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"form": "prose", "haystack": a.haystack.rsplit("/", 1)[-1], "code": code, "sentence": sentence,
                       "target_size": size, "depth": a.depth, "paragraph": k, "paragraphs": len(body),
                       "token_rate": rate, "overhead": overhead, "thinking": a.thinking, "max_tokens": max_tokens,
                       "ttft_s": ttft, "found": found, "found_in_reasoning": code in reasoning, "usage": usage,
                       "content": content, "reasoning": reasoning}, f, indent=1)
    return 0 if found else 1


def longdecode(a):
    """decode tok/s after a long cold prompt (nonce first): the per-token cost of attention over a long context"""
    rows = []
    for rep in range(a.reps):
        nonce = f"[{random.getrandbits(64):016x}] "
        p = nonce + filler(a.size, 50 + rep) + "\nNow write a long, detailed essay about the history of bridges."
        _, n, ttft, tps, usage = chat(a, p, a.tokens, 0.0, extra={"ignore_eos": True})
        rows.append((tps, ttft, usage.get("prompt_tokens"), n))
    print(f"longdecode {a.size}: {statistics.median(r[0] for r in rows):.2f} tok/s after the prompt "
          f"(prompt {rows[0][2]}, {rows[0][3]} tokens out, ttft {statistics.median(r[1] for r in rows):.1f} s, "
          f"reps {', '.join(f'{r[0]:.2f}' for r in rows)})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "exact", "reuse", "needle", "longdecode"])
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="", help="read the key from this file (keeps it off the command line)")
    ap.add_argument("--url", default="http://127.0.0.1:8888"); ap.add_argument("--model")
    ap.add_argument("--streams", default="1,2,4"); ap.add_argument("--temps", default="0,0.7")
    ap.add_argument("--tokens", type=int, default=256); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prefill", default="2048,8192,32768"); ap.add_argument("--no-draft-field", default="")
    ap.add_argument("--size", type=int, help="reuse/longdecode: filler tokens (default 30000 / 32768); needle: target "
                    "prompt tokens (default 24000; --legacy-needle: nominal filler size, default 200000)")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--extra", default="", help='JSON merged into every request body, e.g. \'{"top_k": 20}\'')
    ap.add_argument("--min-reuse", type=float, default=0.9); ap.add_argument("--depth", type=float, default=0.6)
    ap.add_argument("--needle-tokens", type=int, help="needle max_tokens (default 256 thinking off, 2048 low, 64 legacy)")
    ap.add_argument("--reasoning-effort", default="", help="--legacy-needle only")
    ap.add_argument("--thinking", default="off", choices=["off", "minimal", "low", "medium"],
                    help="needle: off = enable_thinking false; else reasoning_effort")
    ap.add_argument("--haystack", default=HAYSTACK); ap.add_argument("--legacy-needle", action="store_true",
                    help="the old random-word needle and size mapping (reproduces results before 2026-12-11)")
    ap.add_argument("--save", help="needle: write the phrase, usage and full reply to this JSON file")
    a = ap.parse_args()
    a.url = a.url.rstrip("/").removesuffix("/v1")
    a.extra_json = json.loads(a.extra) if a.extra else {}
    global API_KEY
    API_KEY = a.api_key or (open(a.api_key_file).read().strip().removeprefix("VLLM_API_KEY=") if a.api_key_file else "")
    try:
        a.model = model_id(a)
        if a.cmd == "exact" and a.tokens == 256:
            a.tokens = 160
        if a.size is None and a.cmd in ("reuse", "longdecode"):
            a.size = 30000  # the old shared default (longdecode's usage line says 32768; runs so far passed --size)
        sys.exit({"bench": bench, "exact": exact, "reuse": reuse, "needle": needle, "longdecode": longdecode}[a.cmd](a))
    except (OSError, ValueError, KeyError) as e:
        print(f"could not run: {e}", file=sys.stderr); sys.exit(2)


if __name__ == "__main__":
    main()
