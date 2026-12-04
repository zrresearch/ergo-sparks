#!/usr/bin/env python3
"""Run ExLlamaV3's convert.py with inclusive wall-clock timers (CUDA-synchronized at entry and exit) on the
quantizer's stages, to see where a layer's time goes. Writes prof.json every 5 minutes and at exit.
  prof_convert.py OUT.json -- <convert.py args>"""
import functools, json, runpy, sys, threading, time, types
import torch
out = sys.argv[1]; args = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, "/ergo/exllamav3")
import exllamav3.modules.quant.exl3_lib.quantize as Q
T, LOCK, T0 = {}, threading.Lock(), time.time()

def timed(name, f):
    @functools.wraps(f)
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            torch.cuda.synchronize(); d = time.perf_counter() - t
            with LOCK:
                s = T.setdefault(name, [0, 0.0]); s[0] += 1; s[1] += d
    return g

NAMES = ["quantize_exl3", "quantize_exl3_batch", "finalize_capture_H", "regularize", "block_ldl", "scaled_ldl",
         "original_H", "ldlq", "ldlq_2hess", "ldlq_batched", "quantize_tiles", "quantize_tiles_frac",
         "quantize_tiles_multigpu", "quantize_tiles_multigpu_sync", "g_scale_search_batch", "g_scale_gss",
         "sample_scale_tiles", "preapply_had_l", "preapply_had_r", "preapply_had_l_", "preapply_had_r_",
         "blockwise_preapply_had_l_", "blockwise_preapply_had_r_", "block_trace", "block_trace_pair_streamed",
         "prepare_H_out", "fallback_quant", "refit_scales", "pack_trellis", "pack_signs", "unrotate_H"]
orig = {}
for n in NAMES:
    if hasattr(Q, n):
        orig[n] = getattr(Q, n); setattr(Q, n, timed(n, orig[n]))
for m in list(sys.modules.values()):          # modules that imported a function by name before the patch
    if m is Q or not isinstance(m, types.ModuleType):
        continue
    for n, f in orig.items():
        if getattr(m, n, None) is f:
            setattr(m, n, getattr(Q, n))

class Ext:
    def __init__(self, e): self._e = e
    def __getattr__(self, n):
        f = getattr(self._e, n)
        return timed("ext." + n, f) if callable(f) and n.startswith(("quantize_tiles", "had", "pack", "reconstruct")) else f
Q.ext = Ext(Q.ext)

def dump():
    with LOCK:
        rows = sorted(T.items(), key=lambda kv: -kv[1][1])
    json.dump({"elapsed_s": time.time() - T0, "inclusive": {k: {"calls": c, "s": round(s, 2)} for k, (c, s) in rows}},
              open(out, "w"), indent=1)
def ticker():
    while True:
        time.sleep(300); dump()
threading.Thread(target=ticker, daemon=True).start()
import atexit; atexit.register(dump)
sys.argv = ["/ergo/exllamav3/convert.py"] + args
runpy.run_path("/ergo/exllamav3/convert.py", run_name="__main__")
