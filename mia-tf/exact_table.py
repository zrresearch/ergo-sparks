#!/usr/bin/env python3
"""Exact vs stock TF Ergo speed table from the interleaved boots (e1/e2 x exact/stock x benchon/benchoff): mean of the
two boots' medians, per-boot values in brackets, and the change of exact vs stock."""
import re, sys
L = "~/research/ergo-sparks/mia-tf/logs"
def load(tag):
    d = {}
    for line in open(f"{L}/{tag}.txt"):
        m = re.match(r"decode T=([\d.]+) (\w+)\s+x(\d):\s+([\d.]+) tok/s", line)
        if m: d[(m[2], m[1], int(m[3]))] = float(m[4])
    return d
out = []
for mode in ("benchon", "benchoff"):
    E = [load(f"e{b}-exact-{mode}") for b in (1, 2)]; S = [load(f"e{b}-stock-{mode}") for b in (1, 2)]
    out.append(f"\n### drafts {'on' if mode == 'benchon' else 'off'}: tok/s total, mean of 2 boots [boot 1 / boot 2]\n")
    out.append("| workload | T | streams | exact | stock | exact vs stock |\n|---|---|---|---|---|---|")
    for k in sorted(E[0], key=lambda k: (k[1], ["prose", "code", "count"].index(k[0]), k[2])):
        e = sum(x[k] for x in E) / 2; s = sum(x[k] for x in S) / 2
        out.append(f"| {k[0]} | {k[1]} | x{k[2]} | {e:.1f} [{E[0][k]:.1f} / {E[1][k]:.1f}] | {s:.1f} [{S[0][k]:.1f} / {S[1][k]:.1f}] | {100*(e/s-1):+.1f} % |")
    for T in ("0.0", "1.0"):
        for n in (1, 2, 4):
            ks = [k for k in E[0] if k[1] == T and k[2] == n]
            r = [sum(x[k] for x in E) / sum(x[k] for x in S) for k in ks]
            out.append(f"- T={T} x{n}: exact vs stock {100*(sum(r)/len(r)-1):+.1f} % (mean of 3 workloads; range {100*(min(r)-1):+.1f} to {100*(max(r)-1):+.1f} %)")
print("\n".join(out))
