# Where Ergo's conversion time goes (2-layer profile, Dec 3–4)

Setup: the same converter tree and settings as the full run (2.5 bpw, 250×2048 calibration rows, mul1
codebook), with the config cut to 2 layers: layer 0 (dense MLP), layer 1 (MoE) and the head. One Spark,
CUDA-synchronized inclusive timers (`prof/prof_convert.py`) and `nvidia-smi dmon` once a second.
Caveat: during layer 0, my Bolt prefill/teacher debug runs shared the GPU for a few minutes.

Wall time: 7171 s (2 h). GPU SM busy: 89% on average (718 samples).

| function (inclusive) | calls | s | share of wall |
|---|---:|---:|---:|
| quantize_exl3_batch (routed experts) | 61 | 5370 | 75% |
| ext.quantize_tiles_frac (Viterbi trellis, half-integer K) | 29371 | 5265 | 73% |
| ldlq_batched (includes its trellis calls) | 63 | 4611 | 64% |
| g_scale_search_batch (includes its trellis calls) | 66 | 519 | 7% |
| quantize_exl3 (attention, dense MLP, head) | 5 | 424 | 6% |
| refit_scales | 525 | 267 | 4% |
| ext.quantize_tiles (integer K: head, dense parts) | 521 | 157 | 2% |
| regularize + LDL + Hadamard + H finalize, all together | — | ~85 | ~1% |

Conclusions:
- About three quarters of the time is one CUDA kernel, `quantize_tiles_frac`, and the GPU is busy while it
  runs. The Python work around it (LDL, Hadamard rotations, regularization) totals about 1%.
- So Python-side changes, bit-exact or not, cannot speed up the conversion noticeably. A real gain would have
  to come from the frac kernel itself.
- Mia's exl3-fast-quant patch reworks `quantize_tiles` (integer K). Ergo's 2.5 bpw experts never call it:
  2% here.
- Upstream's newer kernel work (optimized instances, waves, packed argmin keys) also targets the integer
  kernel. The frac kernel is a separate 234-line kernel (`quant/quantize_tiles_frac_kernel.cuh`) with 3
  instances (KA 1–3, mask 0xaaaa).
- Possible next step, not started: port the integer kernel's optimizations to the frac kernel, gated by a
  bit-exactness test on saved tiles. This needs a go, and it would not help the conversion already
  running.
