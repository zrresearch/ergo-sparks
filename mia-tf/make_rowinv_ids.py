#!/usr/bin/env python3
"""Make ids.json for the TF_ERGO_ROWINV check: texts from wikitext-103 tokenized by the running server's /tokenize.

Texts (token counts): short 700, mid 2600, long 5200 (crosses the 4096 split), from different parts of the corpus.
Output: [{"name": ..., "ids": [...]}, ...].
"""
import argparse, json, urllib.request

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--out")
ap.add_argument("--corpus", default="~/research/ergo-sparks/reference/needle/wikitext103-train-head.txt")
a = ap.parse_args()
KEY = open(a.api_key_file).read().strip().split("=", 1)[-1]
H = {"content-type": "application/json", "authorization": f"Bearer {KEY}"}
text = open(a.corpus, encoding="utf-8", errors="replace").read()


def tok(s):
    r = urllib.request.Request(a.url + "/tokenize", json.dumps({"prompt": s, "add_special_tokens": False}).encode(), H)
    return json.load(urllib.request.urlopen(r, timeout=600))["tokens"]


out = []
for name, n, start in (("short", 700, 100_000), ("mid", 2600, 900_000), ("long", 5200, 1_800_000)):
    ids = tok(text[start:start + n * 6])
    assert len(ids) >= n, (name, len(ids))
    out.append({"name": name, "ids": ids[:n]})
json.dump(out, open(a.out, "w"))
print({e["name"]: len(e["ids"]) for e in out})
