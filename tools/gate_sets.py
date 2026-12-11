#!/usr/bin/env python3
"""Summaries of a gate_packs.py output per text set: held-out passages (category 'passage') vs model-written answers
(every other category), plus each category. gate_sets.py OUT.pt [...]"""
import sys, torch
for p in sys.argv[1:]:
    o = torch.load(p)
    cats = [m["category"] for m in o["meta"]]
    def line(name, idx):
        mask = torch.isin(o["seq"], torch.tensor(idx, dtype=torch.int32))
        kl, t1, nr, nm = o["kl"][mask], o["top1"][mask], o["nll_ref"][mask], o["nll_model"][mask]
        print(f"{name:>14}: n {kl.numel():6d} KL mean {kl.mean():.5f} median {kl.median():.5f} p99 {kl.quantile(0.99):.4f}"
              f" top-1 {t1.mean() * 100:.2f}% ppl ref {nr.mean().exp():.4f} pack {nm.mean().exp():.4f}")
    print(p)
    line("held-out", [i for i, c in enumerate(cats) if c == "passage"])
    line("model-written", [i for i, c in enumerate(cats) if c != "passage"])
    for c in sorted(set(cats) - {"passage"}):
        line(c, [i for i, x in enumerate(cats) if x == c])
