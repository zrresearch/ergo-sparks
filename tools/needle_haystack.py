#!/usr/bin/env python3
"""Build the needle test's natural-prose haystack: the WikiText-2 (raw, v1) test split, fetched row by row from the
Hugging Face datasets-server API (no pyarrow needed), lightly detokenized (" @-@ " -> "-", spaces before punctuation)
and written as plain text. About 1.2 MB, ~280K Ergo tokens: enough for a 136K-token needle with no repeats.
  needle_haystack.py [OUT]     default OUT: reference/needle/wikitext2-test.txt (not committed; CC BY-SA 4.0)
"""
import json, re, sys, time, urllib.request

OUT = sys.argv[1] if len(sys.argv) > 1 else "~/research/ergo-sparks/reference/needle/wikitext2-test.txt"
API = "https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=test"


def fetch(offset):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{API}&offset={offset}&length=100", timeout=60) as r:
                return json.load(r)
        except OSError:
            time.sleep(2 + 3 * attempt)
    raise SystemExit(f"fetch failed at offset {offset}")


def detok(t):
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r" ([.,;:!?)\]'])", r"\1", t)
    t = re.sub(r"([(\[]) ", r"\1", t)
    t = t.replace(" n't", "n't").replace(" 's", "'s")
    return t.strip()


rows, off, total = [], 0, None
while total is None or off < total:
    j = fetch(off); total = j["num_rows_total"]
    rows += [r["row"]["text"] for r in j["rows"]]; off += 100
paras = []
for line in rows:
    s = line.strip()
    if not s:
        continue
    if re.fullmatch(r"(= )+.*( =)+", s):  # section heading: " = Title = " -> blank-line separated title
        paras.append(s.strip("= ").strip())
    else:
        paras.append(detok(s))
import os
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n\n".join(paras) + "\n")
print(f"{len(rows)} rows, {len(paras)} paragraphs, {sum(map(len, paras))} chars -> {OUT}")
