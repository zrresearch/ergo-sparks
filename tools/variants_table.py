#!/usr/bin/env python3
"""Table of the spark-ergo exact follow-up: per variant, pass-2 verdicts (prompts equal to serial out of 5) and speed."""
import json, re, sys, os
L = "~/research/ergo-sparks/logs/exact-variants"
print("| variant | serial A=B | conc2 = serial | conc5 = serial | 2 copies = serial / equal | 5 copies = serial / equal | x1 prose/code/count | x4 prose/code/count | 8K prefill |")
print("|---|---|---|---|---|---|---|---|---|")
for v in sys.argv[1:]:
    f = f"{L}/{v}-2.json"
    if not os.path.exists(f): print(f"| {v} | boot failed or no data |||||||"); continue
    R = json.load(open(f)); ref = R["serialA"]
    eq = lambda cond: sum(R[cond][i]["tokens"] == ref[i]["tokens"] for i in range(5))
    same = lambda cond: (sum(x["tokens"] == ref[0]["tokens"] for x in R[cond]), len({tuple(x["tokens"]) for x in R[cond]}) == 1)
    s2, s5 = same("same2"), same("same5")
    sp = open(f"{L}/{v}-speed.txt").read() if os.path.exists(f"{L}/{v}-speed.txt") else ""
    g = lambda k, n: (re.search(rf"{k}\s+x{n}:\s+([\d.]+)", sp) or [None, "-"])[1]
    pf = (re.search(r"prefill 8192:\s+([\d.]+)", sp) or [None, "-"])[1]
    print(f"| {v} | {eq('serialB')}/5 | {eq('conc2')}/5 | {eq('conc5')}/5 | {s2[0]}/2, {'yes' if s2[1] else 'no'} | {s5[0]}/5, {'yes' if s5[1] else 'no'} | "
          f"{g('prose',1)}/{g('code',1)}/{g('count',1)} | {g('prose',4)}/{g('code',4)}/{g('count',4)} | {pf} |")
