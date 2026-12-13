#!/usr/bin/env python3
"""Table of api_gates bench results: speed_table.py FILE... (tag = file name minus -speed.txt)."""
import re, sys
cols = ["prose x1", "prose x4", "code  x1", "code  x4", "count x1", "count x4", "prefill 8192", "prefill 32768"]
print("| run | " + " | ".join(c.replace("  ", " ") for c in cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for f in sys.argv[1:]:
    t = open(f).read(); row = []
    for c in cols:
        if c.startswith("prefill"):
            m = re.search(rf"{c}:\s+([\d.]+) tok/s", t)
        else:
            m = re.search(rf"decode T=0.0 {c}:\s+([\d.]+) tok/s", t)
        row.append(m.group(1) if m else "-")
    print(f"| {f.rsplit('/', 1)[-1].replace('-speed.txt', '')} | " + " | ".join(row) + " |")
