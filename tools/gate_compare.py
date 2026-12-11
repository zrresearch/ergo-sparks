#!/usr/bin/env python3
"""Determinism check: two gate_packs.py outputs must hold bit-identical per-position arrays. gate_compare.py A.pt B.pt"""
import sys, torch
a, b = (torch.load(p) for p in sys.argv[1:3])
ok = True
for k in ("kl", "top1", "nll_ref", "nll_model", "seq"):
    same = a[k].shape == b[k].shape and torch.equal(a[k], b[k])
    ok &= same
    print(f"{k}: {'identical' if same else 'DIFFERENT'} ({a[k].numel()} positions)")
print("DETERMINISTIC: identical" if ok else "NOT DETERMINISTIC")
sys.exit(0 if ok else 1)
