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

## 2026-12-11 01:29-02:02 dgpp speed suite + API gates, HawkBearPig 3.08, drafts on (template settings)

- Engine: HawkBearPig/dgpp @b3a0f997, release build on spark-max (see 23:06 entry), binary staged to every rank by
  dgpp-cluster. SparkMan launcher ln-mximnxog-ef27de, TP4 over fabsw1: ranks spark-max, spark-dell1, spark-dell3, spark-dell2, CX-7
  port 0 both PCIe halves (100.x/101.x), MTU 9000. Resident weight images off (DGPP_RESIDENT_CACHE=off).
- Pack: HawkBearPig/Ergo-EXL3-3.08bpw @b17ff20d; drafter HawkBearPig/Ergo-dspark-EXL3-4bit-english-code @9fc9ead0.
- Config: deploy/cluster_ergo_exl3-3.08bpw_w4.example.json as shipped except **engine.kv_capacity 196,608**
  (template 481,280; dgpp/CHANGES.md): **served ceiling 186,368 tokens** shared by all requests. FP8 KV, 4 request
  slots, adaptive DSpark verify depth (options 0/2/5/7), sampled drafts at half the request temperature, lookup
  drafting, 2,048-token prefill chunk, 1 GiB prefix cache, decode graphs.
- Client: tools/api_gates.py on manager over the fleet LAN to spark-max :18080; streamed; decode tok/s = (completion
  tokens - 1) / (last - first token) per request, summed over streams; median of 3 reps; 256 tokens; distinct prompt per
  stream; prefill = prompt tokens / TTFT with a random nonce first (cached 0 in every row). Prompts carry no
  reasoning_effort (server default) and the T=0.7 rows use the client's seeds.

coherence prose: sha 8c7074f0e1cb
coherence code: sha fdad71e67368
coherence count: sha 4d020856886b
decode T=0.0 prose x1:   38.14 tok/s total ( 38.14/stream, reps 38.1, 38.2, 36.8)
decode T=0.0 prose x2:   53.64 tok/s total ( 26.82/stream, reps 52.7, 53.6, 55.4)
decode T=0.0 prose x4:   78.33 tok/s total ( 19.58/stream, reps 79.7, 78.3, 75.1)
decode T=0.0 code  x1:   32.53 tok/s total ( 32.53/stream, reps 32.5, 32.4, 32.5)
decode T=0.0 code  x2:   53.89 tok/s total ( 26.95/stream, reps 54.5, 53.7, 53.9)
decode T=0.0 code  x4:   77.33 tok/s total ( 19.33/stream, reps 77.0, 77.3, 77.5)
decode T=0.0 count x1:   34.95 tok/s total ( 34.95/stream, reps 34.9, 34.9, 35.8)
decode T=0.0 count x2:   52.01 tok/s total ( 26.00/stream, reps 52.6, 52.0, 51.2)
decode T=0.0 count x4:   79.37 tok/s total ( 19.84/stream, reps 79.6, 78.7, 79.4)
decode T=0.7 prose x1:   34.35 tok/s total ( 34.35/stream, reps 36.6, 34.4, 32.9)
decode T=0.7 prose x2:   54.03 tok/s total ( 27.02/stream, reps 52.8, 56.6, 54.0)
decode T=0.7 prose x4:   73.62 tok/s total ( 18.41/stream, reps 74.2, 68.8, 73.6)
decode T=0.7 code  x1:   33.06 tok/s total ( 33.06/stream, reps 33.1, 34.8, 32.2)
decode T=0.7 code  x2:   52.33 tok/s total ( 26.17/stream, reps 54.9, 51.1, 52.3)
decode T=0.7 code  x4:   69.77 tok/s total ( 17.44/stream, reps 73.2, 69.8, 68.1)
decode T=0.7 count x1:   47.10 tok/s total ( 47.10/stream, reps 47.1, 47.7, 30.9)
decode T=0.7 count x2:   52.50 tok/s total ( 26.25/stream, reps 52.8, 52.5, 52.1)
decode T=0.7 count x4:   73.43 tok/s total ( 18.36/stream, reps 74.3, 73.2, 73.4)
prefill 2048:    707.1 tok/s, ttft 2.42 s (prompt 1713, cached 0)
prefill 8192:    760.0 tok/s, ttft 8.72 s (prompt 6625, cached 0)
prefill 32768:    777.4 tok/s, ttft 33.82 s (prompt 26288, cached 0)
prefill 170000:    689.1 tok/s, ttft 197.48 s (prompt 136076, cached 0)
rc=0

- Prefill "170000" is the filler's nominal size; the server counted **136,076 prompt tokens** (the target-context
  row, limited by the 186K ceiling).
longdecode 32768: 29.61 tok/s after the prompt (prompt 26293, 256 tokens out, ttft 34.8 s, reps 28.14, 29.61, 31.34)
longdecode 170000: 32.59 tok/s after the prompt (prompt 136080, 256 tokens out, ttft 200.3 s, reps 32.59)
- exact (5 prompts, greedy 160 tokens, serial vs 5 concurrent): 0 differ ->
  PASS on concurrency; the drafts-off half needs a --no-dflash boot (dgpp has no per-request draft switch): pending.
- reuse (24,056-token prompt, 4 follow-up turns): cached share 1.00 on every turn (24,051-24,198 tokens), PASS.
- needle (passphrase at depth 0.5, greedy, 64 tokens): **NOT found at 136,077 tokens**. Follow-up by hand (same
  filler, reasoning_effort low, 400-1,024 tokens): found at 24,076 tokens (74 tokens); not found at 80,076 tokens
  (the reasoning treats the filler as a puzzle and never quotes the passphrase) nor at 136,072 (the reply degenerates
  into repeating the filler words to the token cap). Not yet separated: model vs pack vs dgpp's FP8 KV. To test
  next: bf16 KV (engine.kv_dtype) on the same prompts, and other depths.
