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

## 2026-12-10 23:50 fidelity gate, our pack, 8 held-out passages (deterministic pair)

- Pack: zrresearch-Ergo-exl3-2.5bpw (spark-dell2 ~/ergo/out/ergo-2.5bpw; Amazon-FMR/Ergo-mxfp8 @badd2eca, ExLlamaV3
  1.6.8 ergo fork @ae2f737, 2.5 bpw, head 6).
- Reference: our MXFP8 layer-streaming reference (reference/ergo_ref.py, Amazon's MXFP8 release, FP32 logits). It is
  MXFP8, not BF16.
- Text: 8 passages x 513 tokens (reference/heldout/texts.json), 4,096 scored next-token positions.
- Harness: tools/gate_packs.py --layout ours via tools/gate-pair.sh on spark-dell2: NGC pytorch:26.07, TF32 override
  unset, `torch.use_deterministic_algorithms(True)`, CUBLAS_WORKSPACE_CONFIG=:4096:8; full-vocab KL(ref || pack).
- Result, both runs bit-identical (per-position KL, top-1, NLL arrays): **KL mean 0.05864, median 0.02907,
  p99 0.3796, top-1 88.09 %, ppl 6.2871 (ref) -> 6.4202 (pack)**.
- Finding: without deterministic algorithms the same gate was NOT repeatable. Two runs gave KL 0.05755 and 0.05864, a
  1.9 % spread, from the atomic index_add_ in the per-expert accumulation. The 12-07 gate (0.0586) ran once. From now
  on every gate runs as a deterministic pair.

## 2026-12-11 00:30 fidelity gate, 8 held-out passages: ours vs HawkBearPig 3.08 (deterministic, autotune cache kept)

Same reference (our MXFP8 ergo_ref, not BF16), same 4,096 positions, same harness as the 23:50 entry, plus
EXLLAMAV3_TUNE_CACHE kept on the node (~/ergo/tune) and a warm-up run before the pair (tools/gate-pair.sh).
Warm-up, run 1 and run 2 are bit-identical for both packs.

| Pack | Host | KL mean | median | p99 | top-1 | ppl ref -> pack |
|---|---|---|---|---|---|---|
| ours, zrresearch-Ergo-exl3-2.5bpw (2.5 bpw everything, head 6) | spark-dell2 | 0.05864 | 0.02907 | 0.3796 | 88.09 % | 6.2871 -> 6.4202 |
| HawkBearPig/Ergo-EXL3-3.08bpw @b17ff20d (experts 2-4 bit by layer, dense 5/6, head 6) | spark-dell1 | 0.02084 | 0.00906 | 0.1720 | 92.68 % | 6.2871 -> 6.2684 |

- The HBP pack runs in our ExLlamaV3 ergo fork through name maps only (tools/gate_packs.py --layout ergoq1): its
  fused EXL3 wqkv is split by 128-aligned output tiles into q/k/v (exact slices, shared suh), and the routed
  activation is computed as relu2(u/4) = relu2(u)/16 ahead of the per-expert RMSNorm (FP16 headroom at layer 5).
- Finding: the first HBP pair (00:20, no persisted autotune cache) was not identical (KL 0.02096 vs 0.02101): the
  ExLlamaV3 GEMM autotuner picks kernel shapes and splits by timing on every fresh process. With the cache kept,
  all runs agree. Our pack's fractional-bit kernels did not show it.
- Model-written assistant tokens are not in this table yet (they need a served Ergo to write them: dgpp, next).
