#!/usr/bin/env python3
"""Model-written (every category except passage) and passage rows from a gate_packs.py output: n, KL mean/median/p99,
top-1, ppl ref -> pack. gate_mw.py OUT.pt"""
import sys, torch
o = torch.load(sys.argv[1], weights_only=False)
c = torch.tensor([o["meta"][int(i)]["category"] != "passage" for i in o["seq"]])  # per-position sequence index
for name, mask in (("passage", ~c), ("model-written", c)):
    kl, t1 = o["kl"][mask], o["top1"][mask]  # same reductions as gate_packs.summary()
    print(f"{name}: n {mask.sum().item()} KL mean {kl.mean():.5f} median {kl.median():.5f} p99 {kl.quantile(0.99):.4f} "
          f"top-1 {100 * t1.float().mean():.2f} % ppl {o['nll_ref'][mask].mean().exp():.4f} -> {o['nll_model'][mask].mean().exp():.4f}")
