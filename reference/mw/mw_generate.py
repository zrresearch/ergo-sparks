#!/usr/bin/env python3
"""Generate the model-written assistant turns for the fidelity gate from a served Ergo (OpenAI API; stdlib only).
  mw_generate.py --url http://HOST:PORT --out answers.json [--max-tokens 1024]
Sampling: the release's generation_config (temperature 1.0, top_p 0.99), a fixed seed per item, reasoning_effort low.
"""
import argparse, json, os, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max-tokens", type=int, default=1024); ap.add_argument("--api-key", default="")
a = ap.parse_args()
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")))
h = {"content-type": "application/json"} | ({"authorization": f"Bearer {a.api_key}"} if a.api_key else {})
model = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=h), timeout=60))["data"][0]["id"]
out = {"model": model, "url": a.url, "max_tokens": a.max_tokens, "items": []}
for i, it in enumerate(P["items"]):
    body = {"model": model, "messages": it["messages"], "max_tokens": a.max_tokens, "temperature": 1.0,
            "top_p": 0.99, "seed": 1000 + i, "reasoning_effort": "low"}
    if it.get("tools"):
        body["tools"] = P["tools"]
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), h), timeout=3600))
    ch = r["choices"][0]
    out["items"].append({"name": it["name"], "category": it["category"], "request": body, "message": ch["message"],
                         "finish_reason": ch.get("finish_reason"), "usage": r.get("usage")})
    print(f"{it['name']}: {ch.get('finish_reason')} {r.get('usage', {}).get('completion_tokens')} tokens {time.time() - t0:.1f} s", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
print("saved", a.out)
