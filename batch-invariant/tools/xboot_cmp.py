#!/usr/bin/env python3
"""Compare exact_diag replies across boots: every condition's token ids in each file vs serialA of the first file.
  xboot_cmp.py REF.json OTHER.json..."""
import json, sys
ref = json.load(open(sys.argv[1]))["serialA"]
for f in sys.argv[1:]:
    R = json.load(open(f)); bad = []; n = 0
    for cond, rows in R.items():
        for i, x in enumerate(rows):
            j = 0 if cond in ("same2", "same5", "conc2_p0copy") else i
            n += 1
            if x["tokens"] != ref[j]["tokens"]:
                t1, t2 = ref[j]["tokens"], x["tokens"]
                k = next((q for q in range(min(len(t1), len(t2))) if t1[q] != t2[q]), min(len(t1), len(t2)))
                bad.append(f"{cond}[{i}]@{k}")
    print(f"{f.rsplit('/', 1)[-1]}: {n - len(bad)}/{n} replies equal to {sys.argv[1].rsplit('/', 1)[-1]} serialA" + (f"; differ: {' '.join(bad)}" if bad else ""))
