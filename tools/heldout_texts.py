#!/usr/bin/env python3
"""Held-out text for the Ergo KL gate: 8 passages written after Ergo's release (our own papers, code and notes from
December 2026), so none can be in its training data or in ExLlamaV3's calibration set. Each passage starts some way
into its file (past headers) and is cut to 512 tokens on the node (heldout_ids.py). Writes reference/heldout/texts.json.
"""
import html, json, re
R = "~/research"
SRC = [  # (name, file, start marker or offset)
    ("prose-ripple-paper", f"{R}/ripple-65b/paper/ripple-paper.html", 4000),
    ("prose-inkling-paper", f"{R}/inkling-2/paper/inkling-paper.html", 12000),
    ("prose-lsb-paper", f"{R}/learning-spark-builds/paper/paper.html", 5000),
    ("md-loops-notes", f"{R}/learning-spark-builds/evals/LOOPS.md", 0),
    ("py-sparkq2", f"{R}/tools/sparkq2.py", 0),
    ("py-ergo-ref", f"{R}/ergo-sparks/reference/ergo_ref.py", 2000),
    ("cuda-gqa256", f"{R}/learning-spark-builds/engine/tensorfold/zig/kernels/cuda/lsb_gqa256.cu", 0),
    ("md-r3-round", f"{R}/learning-spark-builds/speed/rounds/R3.md", 0),
]


def text_of(path):
    t = open(path, encoding="utf-8").read()
    if path.endswith(".html"):
        t = re.sub(r"(?s)<(script|style)\b.*?</\1>", " ", t)
        t = re.sub(r"<[^>]+>", " ", t)
        t = html.unescape(t)
        t = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", t))
    return t


out = []
for name, path, off in SRC:
    t = text_of(path)[off:off + 6000]
    out.append({"name": name, "file": path.replace(R + "/", ""), "offset": off, "text": t})
    print(name, len(t), "chars")
json.dump(out, open(f"{R}/ergo-sparks/reference/heldout/texts.json", "w"), indent=1)
