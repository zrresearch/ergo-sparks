# Ergo on 4 Sparks: benchmark log

Every measurement, newest last, each with its full settings (playbook rule 1). Hosts: the four Dell Sparks on the
fabsw1 switch (rank 0 = spark-max, then spark-dell1, spark-dell3, spark-dell2), GB10, 121.6 GiB MemTotal each.

## 2026-12-10 23:06 dgpp loader vs our pack (refusal, recorded)

- Engine: HawkBearPig/dgpp @b3a0f997 (2026-12-10), built on spark-max as user: `cmake --preset release
  -DDGPP_ENABLE_VIDEO=OFF`, CUDA 13.0.88, g++ 13.3, target dgpp_serve_app (6 min 44 s). PCRE2 from the SHA256-pinned
  FetchContent (no system pcre2-dev). No sudo, no setup.sh/setup.py, no apt.
- Command (spark-dell2, world 1, memory plan only, API bound to 127.0.0.1):
  `dgpp-serve --checkpoint-dir ~/ergo/out/ergo-2.5bpw --bind-host 127.0.0.1 --memory-plan`
- Result: `ERROR serve: Ergo config.quantization_config.layout: only the ergoq-1 tensor layout is implemented, got ''`
  (log: logs/dgpp-our-pack-refusal.log).
- Why a relabel would not help (checked in dgpp's source and in our pack's headers):
  - dgpp's Ergo loader reads only `ergoq-1`: one file per layer, attention as one fused EXL3 `wqkv`
    (src/models/ergo/loader.cpp:218), codebook mul1 (config.cpp:152-155).
  - Its kernels are compiled for integer widths only: routed 2-6, dense 5 and 6 (docs/ergo_plan.md section 2).
  - Our pack stores every matrix at a fractional 2.5 bits (trellis last dim 40 = 2.5 x 16), attention included.
  - Our q, k and v were quantized separately and their input-side scales (suh) differ, checked byte for byte on
    layers 1 and 3. They cannot be joined into one wqkv without requantizing.
- Mia-AiLab's pack is refused by the same checks: codebook mcg, and BF16 dense weights.
