#!/usr/bin/env python3
"""Decode table (x1/x2/x4 per workload, one temperature) and prefill table from suite logs.
  cmp_table.py decode TEMP LABEL=bench.txt ...      cmp_table.py prefill LABEL=prefillA.txt,prefillB.txt ..."""
import re, sys
mode = sys.argv[1]
if mode == "decode":
    temp = sys.argv[2]
    print(f"| T={temp} tok/s | prose x1 / x2 / x4 | code x1 / x2 / x4 | count x1 / x2 / x4 |\n|---|---|---|---|")
    for spec in sys.argv[3:]:
        lab, f = spec.split("=", 1); t = open(f).read(); cells = []
        for w in ("prose", "code ", "count"):
            v = [re.search(rf"decode T={temp} {w} x{s}:\s+([\d.]+)", t) for s in (1, 2, 4)]
            cells.append(" / ".join(f"{float(m.group(1)):.1f}" if m else "-" for m in v))
        print(f"| {lab} | " + " | ".join(cells) + " |")
else:
    rows = {}
    for spec in sys.argv[2:]:
        lab, fs = spec.split("=", 1)
        for f in fs.split(","):
            for m in re.finditer(r"prefill \d+:\s+([\d.]+) tok/s, ttft ([\d.]+) s \(prompt (\d+)", open(f).read()):
                rows.setdefault(lab, []).append((int(m.group(3)), float(m.group(1)), float(m.group(2))))
    labs = list(rows)
    print("| prompt tokens | " + " | ".join(f"{l} tok/s (TTFT s)" for l in labs) + " |\n|---|" + "---|" * len(labs))
    n = max(len(v) for v in rows.values())
    for i in range(n):
        pt = next(rows[l][i][0] for l in labs if i < len(rows[l]))
        print(f"| {pt:,} | " + " | ".join(f"{rows[l][i][1]:,.0f} ({rows[l][i][2]:.1f})" if i < len(rows[l]) else "-" for l in labs) + " |")
