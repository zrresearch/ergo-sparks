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

## 2026-12-11 04:17-04:21 one autotune cache for every gate host (cross-host exactness)

- Problem: HBP 3.08 on the 8 held-out passages gave KL 0.02084 on one Dell and 0.02101 on another, each host
  deterministic with its own ExLlamaV3 coop autotune cache (~/ergo/tune/coop_autotune_v1.bin, EXLLAMAV3_TUNE_CACHE in
  tools/gate-run.sh).
- Cache format (exllamav3_ext/quant/coop_autotune.cu): 16-byte header, 32-byte records {hash, tag, block_dim, num_sms,
  concurrency}; the hash covers M bucket, K, N, bits, codebook, device, cc and SM count, so each pack's shapes get
  their own records. tools/tune_merge.py merges caches (first file wins on a conflict) and reports conflicts.
- The three host caches: spark-dell1 (HBP + Mia) 37 records, spark-dell2 (ours) 12, spark-dell3 (HBP) 26. spark-dell1 and spark-dell3
  disagree on exactly **one** record (hash 505818b8d7f025e1: tag 3 / block 512 vs tag 4 / block 256), the whole
  0.8 % cross-host gap. spark-dell1 and spark-dell2 share no hashes.
- Shared cache: spark-dell1 + spark-dell2 = 49 records (tune/shared-v1.bin, md5 cca2d429...), installed on all three gate hosts; each
  host's old cache kept as coop_autotune_v1.bin.pre-shared-20261211.
- Check: HBP 3.08, held-out passages, one run on spark-dell3 with the shared cache: **KL 0.02084, median 0.00906, p99
  0.1720, top-1 92.68 %, ppl 6.2871 -> 6.2684; per-position kl/top1/nll arrays bit-identical to spark-dell1's 00:24 run**
  (tools/gate_compare.py). Cross-pack and cross-host numbers below all use this one cache.

## 2026-12-11 04:21-04:41 fidelity gate, 3 packs x 2 text sets (deterministic pairs, one autotune cache)

- Reference: our MXFP8 layer-streaming reference (reference/ergo_ref.py, Amazon-FMR/Ergo-mxfp8 @badd2eca, FP32
  logits), not BF16. Two reference files in one run: ref-heldout.pt (8 passages x 513 tokens, 4,096 scored positions)
  and ref-mw.pt (30 model-written answers, 13,201 scored assistant tokens, 6 categories; prompts rendered with the
  checkpoint's chat template and scored from the first assistant token).
- **Bias**: the model-written answers were generated by dgpp serving HawkBearPig 3.08 with its DSpark drafter
  (01:29-02:12 entry, reference/mw/answers.json). Scoring a pack on text it wrote itself favors that pack slightly:
  HBP's perplexity on this text is below the MXFP8 reference's (1.4605 vs 1.5781), the other two packs' are above.
- Harness: tools/gate-pair.sh (warm-up + 2 runs, gate_compare.py bit-for-bit) with `--ref ref-heldout.pt --ref
  ref-mw.pt`, NGC pytorch:26.07, TF32 override unset, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8,
  shared autotune cache tune/shared-v1.bin on every host (md5 unchanged after all runs: no new kernel choices were
  tuned on any host). Ours on spark-dell2, HBP on spark-dell3, Mia on spark-dell1, in parallel.
- Every pair bit-identical (17,297 positions). Mia's first run 1 failed at load with CUDA out of memory (embedding
  allocation 30 s after the warm-up exited, 89 GiB page cache on the host); rerun 04:35 passed and matched run 2.
- Held-out numbers are identical to the earlier single-ref runs for all three packs (with HBP now on spark-dell3).

| Pack | Text set | n | KL mean | median | p99 | top-1 | ppl ref -> pack |
|---|---|---|---|---|---|---|---|
| ours 2.5 | held-out passages | 4,096 | 0.05864 | 0.02907 | 0.3796 | 88.09 % | 6.2871 -> 6.4202 |
| Mia 2.50 | held-out passages | 4,096 | 0.04136 | 0.01816 | 0.2594 | 89.92 % | 6.2871 -> 6.2988 |
| HBP 3.08 | held-out passages | 4,096 | 0.02084 | 0.00906 | 0.1720 | 92.68 % | 6.2871 -> 6.2684 |
| ours 2.5 | model-written (HBP) | 13,201 | 0.26888 | 0.00930 | 3.2216 | 85.14 % | 1.5781 -> 1.8844 |
| Mia 2.50 | model-written (HBP) | 13,201 | 0.20175 | 0.00524 | 2.8262 | 87.42 % | 1.5781 -> 1.7649 |
| HBP 3.08 | model-written (HBP) | 13,201 | 0.12262 | 0.00246 | 1.6735 | 90.70 % | 1.5781 -> 1.4605 |

Model-written, by category (KL mean / top-1):

| Category | n | ours 2.5 | Mia 2.50 | HBP 3.08 |
|---|---|---|---|---|
| chat | 2,804 | 0.33415 / 82.77 % | 0.27128 / 84.95 % | 0.15506 / 88.66 % |
| code | 3,072 | 0.25520 / 85.19 % | 0.19831 / 87.27 % | 0.11363 / 91.11 % |
| code_edit | 1,536 | 0.26003 / 84.96 % | 0.17048 / 87.76 % | 0.12179 / 90.82 % |
| math | 2,496 | 0.18529 / 90.62 % | 0.13430 / 92.39 % | 0.09527 / 93.75 % |
| tools | 1,245 | 0.15416 / 88.76 % | 0.10579 / 91.41 % | 0.08117 / 93.17 % |
| writing | 2,048 | 0.37830 / 79.54 % | 0.27571 / 82.28 % | 0.15087 / 87.55 % |

- Ranking is the same on both sets (HBP 3.08 < Mia 2.50 < ours 2.5). Ratios to HBP: held-out ours 2.81x, Mia 1.98x;
  model-written ours 2.19x, Mia 1.65x (the HBP-written text narrows the gaps less than it flatters HBP's ppl).
- Model-written KL means are 4-6x the passage means while the medians are lower: most assistant tokens are
  near-certain (math median 1e-5), and a few high-entropy positions (p99 1.7-3.2) carry the mean.
- Per-sequence outputs: ~/ergo/runs/gate-{ours,hbp308,mia250}-both-r{0,1,2}.pt on the gate hosts; summaries
  logs/gate/sets-summary.txt (tools/gate_sets.py).

## 2026-12-11 04:41-05:13 dgpp plain boot A: HawkBearPig 3.08, drafts off, FP8 KV (exact drafts-off half + old needle)

- Settings: SparkMan launcher ln-mximnxog-ef27de, dgpp @b3a0f997, TP4 on the 4 Dells (fabsw1), deployment
  dgpp/ergo-3.08-w4-kv196k.json (engine.kv_dtype fp8, kv_capacity 196,608, served ceiling 186,368, prefix cache
  1 GiB, max_concurrency 4), knobs `--no-dflash --memory-headroom-gib 2` (no DSpark drafter, no MTP). Memory plan per
  rank 105.88 GiB + 1.43 GiB page records, leaving 6.54-7.89 GiB (spark-dell3 lowest). Serving at 04:54.
- **exact, drafts off vs drafts on: PASS.** Greedy, 160 tokens, 5 prompts: serial shas 97fe07970c1d, c60704571b18,
  137928679ad5, ed99a7ec15c2, cf8776f95c94, equal to the drafts-on boot's (01:29-02:02 entry), and 5 concurrent equal
  serial. Drafting is exact on this engine (logs/suite/dgpp-hbp308-plain-fp8-exact.txt).
- Old needle sweep (tools/needle-sweep.sh before the fix, random-word filler): found=False at every size. That was the
  test, not the context: the replies reason about the word filler as a puzzle and spend the budget; the low/1,024 form
  changed nothing because Ergo's chat template reads only `enable_thinking`, not `reasoning_effort`; and nominal size
  30000 sent 160,076 tokens (api_gates.py turned a needle --size of 30000, the shared default, into 200000). Replies
  in logs/suite/dgpp-hbp308-plain-fp8-needle-*.json; log logs/suite-dgpp-hbp308-plain-fp8.log.

## 2026-12-11 05:16-05:32 needle, fixed test: found at every size and depth up to 138K (boot A, FP8 KV)

- Test (tools/api_gates.py needle, since 2026-12-11): haystack = WikiText-2 raw v1 test split (tools/needle_haystack.py,
  Hugging Face datasets-server rows, light detokenization; 2,891 paragraphs, 1,231,779 chars, sha256 09463a86...;
  not committed), whole paragraphs up to the target size; one sentence "The secret passphrase for the archive is
  <10 hex>." inserted between paragraphs at the depth; question "What is the secret passphrase for the archive, as
  stated in the text above? Reply with the passphrase only."; `chat_template_kwargs.enable_thinking=false`, greedy,
  max_tokens 256; found = the hex code in the reply's content. Size: tokens per character measured on the server from
  two prompts cut from the haystack's end (0.2244 tokens/char + 57.8 fixed); the text used is denser than that
  sample, so prompts came out 1.5-5.5 % over target (actual counts below). `--legacy-needle` and `LEGACY=1 needle-sweep.sh`
  reproduce the old test exactly.
- Server: boot A as above (FP8 KV, drafts off, kv 196,608). Each prompt cold (prefill 636-711 tok/s from TTFT).

| Prompt tokens | Depth | Paragraph | TTFT s | Found | Reply tokens |
|---|---|---|---|---|---|
| 25,311 | 0.5 | 129 / 220 | 35.6 | yes | 11 |
| 65,133 | 0.5 | 275 / 638 | 95.4 | yes | 10 |
| 101,651 | 0.5 | 484 / 996 | 154.6 | yes | 10 |
| 138,047 | 0.5 | 679 / 1,450 | 217.2 | yes | 9 |
| 138,048 | 0.1 | 142 / 1,450 | 217.3 | yes | 10 |
| 138,048 | 0.9 | 1,203 / 1,450 | 218.6 | yes | 10 |

- Every reply is the code alone (no reasoning tokens). JSONs: logs/suite/dgpp-hbp308-plain-fp8-needle2-*.json; log
  logs/needle2-dgpp-hbp308-fp8-bootA.log.
- Against the drafts-on manual results (01:29-02:02 entry: found at 24,076, not found at 80,076 or 136,072, random-word
  filler, reasoning on): the failures were the old test. With natural prose and reasoning off, HBP 3.08 with FP8 KV
  retrieves at 138K at depths 0.1/0.5/0.9. Boot B (bf16 KV, kv 163,840) was not run: its condition (the fixed needle
  still failing at long context) was not met, so FP8 KV shows no retrieval loss to separate here. Not covered: depths
  other than 0.1/0.5/0.9, sizes above 138K (pool ceiling 186,368), drafts on with the fixed test.
- dgpp launcher stopped 05:32:45; all 4 Dells idle (no GPU processes, 116.1-116.5 GiB available).

## 2026-12-12 03:34-04:01 spark-ergo baseline: Mia 2.50 bpw, TP4, DSpark K=7 (same speed suite + API gates as dgpp)

- Engine: mjjjjaazing/spark-ergo @e3ccaf8 with the security review's conditions (branch fabsw1-contained d7f8397:
  sparknet pinned to b01f350d, `--no-build-isolation`), image spark-ergo-exl3:d7f8397 built from source on spark-dell1 as
  user (base vllm/vllm-openai@sha256:76fa1e0c, vcruz305/exllamav3 @10593655), copied by docker save|load to the other
  three Dells (identical layers). Profile tp4-ring-exl3-250 as shipped, rendered by `spark-ergo render` with
  spark-ergo/nodes.fabsw1.json (ring4 mapped onto fabsw1: links 0-1 and 2-3 on CX-7 port 0 (100/101.x), 1-2 and 3-0 on
  port 1 (106/107.x)); spark-dell1's NCCL_IB_HCA set to its mlx5_* names. Ranks spark-max, spark-dell1, spark-dell3, spark-dell2.
- Pack: Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks @0e4091a2 (library, sha-checked), sliced into TP4 rank dirs with the
  repo's shard_ergo_tp4.py inside the image as user (79.3 GiB of experts per rank + 47.5 GiB dense, 84 files); Mia's
  repo has no tokenizer.model, which vLLM's Ergo tokenizer needs (boot 1 failed on it), so Amazon-FMR/Ergo-mxfp8
  @badd2eca's tokenizer.model (sha256 8146667a, the same file HBP ships; tokenizer.json identical in all three) was
  added to every rank dir. Drafter HawkBearPig/Ergo-dspark-EXL3-4bit @cd22e072 (K=7, BF16 draft KV pool).
- Serving: FP8 KV 8 GiB/rank, 524,288 max context, 8 seqs, prefix caching, server sampling default T 0.7 / top_p 0.95
  (requests set their own). Contained run: containers as uid 1000, no host HF-cache mount, HF_HUB_OFFLINE=1, default
  seccomp (no `--security-opt` passed), no restart policy, API on spark-max's fleet LAN address :8000 with an API key
  (unauthenticated /v1/models = 401). Because of the key, SparkMan launcher ln-mxk88k7y-6c17e8 is start/stop only and
  shows starting/failed by design (its probe is refused). Ready 210 s after start. MemAvailable 8-9 GiB per node.
- Client: tools/api_gates.py via tools/api-suite.sh (key from a file, `API_KEY_FILE`), LONG 170000, same as the dgpp
  entry above. Greedy coherence (thinking off): 17*23 = 391, Canberra, correct two-sentence Rayleigh answer.

| Measure | dgpp + HBP 3.08, drafts on (12-11 01:29) | spark-ergo + Mia 2.50, DSpark K=7 |
|---|---|---|
| decode T=0 prose x1 / x2 / x4 (tok/s total) | 38.1 / 53.6 / 78.3 | 31.4 / 47.4 / 68.6 |
| decode T=0 code x1 / x2 / x4 | 32.5 / 53.9 / 77.3 | 32.4 / 58.2 / 75.5 |
| decode T=0 count x1 / x2 / x4 | 35.0 / 52.0 / 79.4 | 38.6 / 52.5 / 85.1 |
| decode T=0.7 prose x1 / x2 / x4 | 34.4 / 54.0 / 73.6 | 29.5 / 47.7 / 72.1 |
| decode T=0.7 code x1 / x2 / x4 | 33.1 / 52.3 / 69.8 | 29.3 / 53.5 / 76.4 |
| decode T=0.7 count x1 / x2 / x4 | 47.1 / 52.5 / 73.4 | 34.9 / 57.7 / 78.1 |
| prefill 2K / 8K / 32K prompt (tok/s, cold) | 707 / 760 / 777 | 1,552 / 1,618 / 1,779 |
| prefill 136K prompt (tok/s, TTFT) | 689 (197.5 s) | 1,916 (71.0 s) |
| decode after 26K prompt | 29.6 | 24.1 |
| decode after 136K prompt | 32.6 | 35.4 |
| exact: 5 greedy prompts, serial vs 5 concurrent | PASS (0 differ) | **FAIL: all 5 differ** |
| reuse: 24K-token prompt, follow-up turns | cached share 1.00 every turn | not checkable: server reports no cached-token count (second turn wall 1.8 s vs 11.8 s cold first turn; the test stops there) |
| needle (prose, depth 0.5, thinking off) | found at 138,047 tokens (FP8 KV, drafts off, 12-11 05:16) | found at 138,047 tokens (TTFT 73.9 s, 9 tokens) |

- Prefill is 2.2-2.8x dgpp's on every size; decode is within about ±20 % of dgpp per row (lower on prose/T=0.7 single
  stream, higher on count and code x4). Different packs (Mia 2.50 vs HBP 3.08) and drafters, so this compares stacks
  as shipped, not engines on one pack.
- exact FAIL: greedy output of the same prompt changes when 4 other requests run beside it (serial shas 2cb165bb9b03,
  925c99bb24f8, 0e798bbe96d9, c298e7d8283d, 7b2ec9072ec7; concurrent all different). dgpp passed the same test. Cause not
  investigated (batch-shape-dependent kernels and DSpark verification are candidates; spark-ergo's own "0 det diffs"
  gate is not this test). The drafts-off half needs a profile without the drafter.
- Not run: the 3-pack KL gate is offline (gate_packs.py; Mia 2.50 = KL 0.04136 held-out, 12-11 entry), so no new
  fidelity number here. Raw outputs: logs/suite/spark-ergo-mia250-*.txt, logs/spark-ergo-baseline.log; boot 1 failure
  logs/spark-ergo-baseline.try1.log. Launcher stopped 04:01; all 4 Dells idle.

## 2026-12-12 04:04-04:24 spark-ergo exact-test failure: diagnosis (no code changes, same image and weights)

- Server: the 03:34 baseline setup, restarted through launcher ln-mxk88k7y-6c17e8. Boot A 04:04 (profile as shipped,
  DSpark K=7 drafts on; healthy in 170 s). Boot B 04:12 (drafts off: the same rendered run scripts minus
  `--speculative-config` and `--draft-kv-pool`, chosen by `~/spark-ergo/mode`; healthy in 140 s; mode file removed
  after). Prefix caching on in both (as shipped).
- Client: tools/exact_diag.py, the 5 exact-test prompts (T=0, seed 7, 160 tokens, server-default reasoning), non-streamed
  with logprobs and token ids. Runs per pass: serial twice, pairs (0,1)(2,3)(4,0), 5 distinct at once, 2 and 5
  identical copies of prompt 0 at once. "First diff" = first token id that differs from the first serial run;
  "margin" = top-1 minus top-2 logprob of the serial run at that token. Every chosen token in every run (serial and
  concurrent, 13 replies checked: 3 serial, 5 distinct and 5 identical concurrent) is the top-1 of its own returned logprobs: sampling is greedy throughout. Where they
  differ, the logits themselves differ.

| Condition | Drafts on, pass 1 (cold boot) | Drafts on, pass 2 | Drafts off, pass 1 | Drafts off, pass 2 |
|---|---|---|---|---|
| serial vs serial | 4/5 differ (tokens 4-38) | **5/5 same** | 5/5 same* | 5/5 same |
| 2 concurrent (pairs) | 5/5 differ (tokens 7-29) | 5/5 differ (4-29) | 5/5 differ (3-31) | 5/5 differ (3-21) |
| 5 distinct concurrent | 5/5 differ (4-53) | 5/5 differ (4-29) | 5/5 differ (7-49) | 5/5 differ (0-58) |
| 2 identical copies | both differ from serial; differ from each other | same | both differ (token 8); copies equal | differ; copies differ |
| 5 identical copies | all differ; copies differ | all differ; copies differ | all differ; 4 of 5 equal | all differ at token 8; copies differ later |
| margin at first diff | 0.09-1.6 | 0.03-4.5 | 0.03-2.0 | 0.03-1.4 |

  *Drafts-off pass 1 was not fully cold: two timed-out attempts had already sent some of its prompts.
- Pass-1 serial difference = prefix cache, not warm-up: on a warm server, a never-seen prompt run three times gives run 1
  (cold prefill) != run 2 (prefix-cache hit) for 5/5 prompts (first diff tokens 9, 23, 34, 3, 7 drafts on; 9, 5, 132,
  6, 1 drafts off), and run 2 == run 3 always (logs/exact-diag-cold-vs-cached*.txt). Warm serial replies were identical
  across both passes.
- What changes: wording and choices inside the reasoning, not facts, in every pair read (serial vs 5 concurrent, both
  boots). Example, prompt 2: "I'll respond with a simple list of the first twelve primes..." vs "I'll respond with the
  first twelve primes..."; both list the same primes and the same running sum. Prompt 4 (drafts off): one picks a real
  book (The Left Hand of Darkness), the other weighs a fictional one. No wrong numbers or facts seen in 160 tokens.
- Likely cause: batch-shape-dependent kernel selection and numerics in spark-ergo's plugin, so a token's logits depend
  on how many tokens share its forward step (concurrency, verification depth, how much of the prompt the prefix cache
  covers). Not DSpark: drafts off fails the same way. Evidence (read only, spark-ergo e3ccaf8 vllm_plugin, ExLlamaV3
  fork 10593655 and sparknet b01f350d in the image):
  - Dense layers (ergo_exl3_quant.py:161-185): M <= SPARK_ERGO_SM121_FP8_GEMV_MAX_M (8 in this profile) runs the W8A16
    GEMV on BF16 activations; M > 8 quantizes activations to FP8 per token and runs a CUTLASS FP8 GEMM. The same row
    gets BF16 or FP8 activations depending on the batch.
  - Routed MoE (kernels.py:545-600): 1 token and up to the mgemm limit -> exl3_mgemm; exactly 5-6 tokens -> exl3_moe_coop;
    8..1024 tokens (TP_MOE_FUSED_MIN/MAX) -> exl3_moe_mixedk; prefill -> grouped FP8 prefill. Different kernels with FP16
    intermediates ("squares up(x) in FP16", kernels.py:102-103). With drafts on, one request verifies 8 tokens per step,
    so 1 request and 2+ requests already take different paths.
  - ExLlamaV3 GEMM autotune keyed per row count (kernels.py:205-224, SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS=64): each M gets
    its own timed kernel choice (the same mechanism that made our 3-pack gate differ across hosts on 12-11).
  - Attention (triton_attn_sm121.py:425-430): 32 split-K softmax segments for <= 2 sequences or <= 9 tokens, 16
    otherwise; BLOCK_M 64 vs 16 by query length. The FP8 Q scale is a unit constant, so no cross-row amax coupling there
    (the author's comment says this was done for determinism).
  - Decode collectives: sparknet one-shot ReduceScatter at T >= 8 (DECODE_RS_MIN_TOKENS), NCCL below. sparknet reduces
    peers in fixed rank order in FP32 (sparknet/oneshot/_device.py:370-424), so it switches path with T but is not
    itself nondeterministic.
  - Identical copies diverging from each other in the same run points to row-position or scheduling effects as well
    (ExLlamaV3 MoE kernels hand out work with atomic counters, exl3_moe_kernel.cuh:410/642; copies also race for the
    prefix cache: one prefills cold, the others hit it). Not pinned to one kernel.
  - Mia's README and spark-ergo's docs make no batch-invariance claim. spark-ergo's own "0 det diffs" gate
    (eval_gate.py:234-242) repeats each case serially after a priming pass, which on this server is exactly the
    configuration that is deterministic (warm, serial, prefix-cache hit).
- Not tested: batch-invariant vLLM settings, prefix caching off, per-kernel isolation (each needs a config experiment;
  no code was changed). Logs: logs/exact-diag-*.txt and logs/exact-diag/*.json. Server stopped 04:24:36; 4 Dells idle.

## 2026-12-12 10:03-11:43 spark-ergo exact follow-up: prefix caching off, batch-invariant mode, kernel switches (no code, no rebuild)

- Same image (spark-ergo-exl3:d7f8397), weights and containment as the 03:34 entry; every variant booted through launcher
  ln-mxk88k7y-6c17e8 (start script picks run-rN-<variant>.sh from ~/spark-ergo/mode; mode file removed after). Variants are
  the rendered profile plus container env / engine flags only (spark-ergo/launch/rendered/variants/); the active values
  were read back from inside rank 0 (`docker exec env`, container args) at each boot.
- Per variant: tools/exact_diag.py twice (pass 1 starts cold; pass 2 is the verdict: serial x2, pairs, 5 distinct, 2 and
  5 identical copies; 160 greedy tokens, server-default reasoning), then `api_gates.py bench --streams 1,4 --temps 0
  --tokens 256 --reps 2 --prefill 8192`. Drafts on (DSpark K=7) unless named.
- Variants: base = profile as shipped; nopc = `--no-enable-prefix-caching` (retention interval dropped);
  bi = VLLM_BATCH_INVARIANT=1 (the image's vLLM 0.1.dev26190 reads it in envs.py; no rebuild; the server logged its
  batch-invariance sampling warning); gemv0 = SPARK_ERGO_SM121_FP8_GEMV_MAX_M=0 (dense always FP8 activations + CUTLASS);
  rsoff = SPARK_ERGO_DECODE_RS_MIN_TOKENS=0 (no sparknet ReduceScatter in decode); moe1 = SPARK_ERGO_DECODE_MOE_SM121=0 +
  SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS=1 (one MoE family, mixedk, for 1-1024 tokens); seg16 = SPARK_ERGO_SM121_ATTN_SEGMENTS=16
  (no 32/16 split-K switch); tune1 = SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS=1 (no timed autotune above 1 row); all = every switch
  above plus prefix caching off; nodraft-alleager = all + drafts off + `--enforce-eager` (no CUDA-graph padding).

| Variant | serial = serial (pass 1, cold) | serial = serial (pass 2) | pairs = serial | 5 distinct = serial | 2 copies = serial; equal to each other | 5 copies = serial; equal | x1 prose/code/count tok/s | x4 prose/code/count | 8K prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|
| base | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 29.6 / 35.6 / 37.0 | 71.0 / 76.2 / 77.5 | 2,168 |
| nopc | **5/5** | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 28.6 / 35.9 / 34.6 | 69.4 / 77.4 / 74.6 | 2,140 |
| bi | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 32.2 / 29.7 / 35.5 | 73.2 / 78.8 / 77.3 | 1,910 |
| gemv0 | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 32.2 / 38.2 / 32.0 | 71.6 / 76.6 / 72.1 | 2,169 |
| rsoff | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; yes | 0/5; no | 34.3 / 34.0 / 33.0 | 70.1 / 77.6 / 75.6 | 2,192 |
| moe1 | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 22.1 / 22.4 / 20.8 | 48.6 / 50.2 / 51.6 | 2,149 |
| seg16 | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 32.3 / 32.8 / 37.2 | 69.2 / 77.6 / 76.1 | 2,139 |
| tune1 | 1/5 | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 32.4 / 31.1 / 32.0 | 73.1 / 73.0 / 77.2 | 2,113 |
| all | **5/5** | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 18.9 / 22.6 / 25.6 | 43.4 / 47.8 / 53.0 | 1,933 |
| nodraft-alleager | **5/5** | 5/5 | 0/5 | 0/5 | 0/2; no | 0/5; no | 14.6 / 14.6 / 14.5 | 35.6 / 35.2 / 35.2 | 2,167 |

- **No switch, and no combination of the switches available without code changes, makes concurrent output equal serial
  output.** Every variant gives 0/5 on pairs and on 5 distinct prompts, and identical copies run together still differ
  from serial and (except 2 copies under rsoff) from each other. First differing tokens stay early (0-94; most 4-30).
- Prefix caching off (nopc, all, nodraft-alleager) removes the other effect found at 04:04: the first, cold run of a prompt
  now equals its repeats (5/5 vs 1/5 with caching on). Cost: within the run-to-run spread of this short check
  (decode -3 % to +1 %, 8K prefill -1 %), but repeated prompts lose their cache hits.
- Speed costs of the switches (2 reps, so single-stream rows move by about ±10 % between runs of the same build):
  bi, gemv0, rsoff, seg16, tune1 are within that noise (bi -12 % on 8K prefill); moe1 costs 25-44 % (x1) and 32-34 % (x4)
  of decode; all costs 31-37 % (x1) and 32-39 % (x4); all + drafts off + eager costs 51-61 % (x1) and 50-55 % (x4).
- Where the remaining variance sits (by elimination): kernels without an env switch: the ExLlamaV3 MoE and GEMM kernels
  themselves (work split and scheduling by total rows: atomic work-queue counters in exl3_moe_kernel.cuh:410/642,
  coop/mixedk tiling), the routed-expert grouping across tokens, and NCCL's own algorithm and chunk choice by message
  size. Each needs a code-level fix (batch-invariant kernels or fixed splits), which this run did not do.
- Logs: logs/spark-ergo-variants.log, logs/spark-ergo-variants2.log, logs/exact-variants/ (per-variant exact text + JSON,
  speed). Server stopped 11:43:09; all 4 Dells idle.
- dell1 cleanup (same go, 10:01): rank 0 on spark-max, rank 2 on spark-dell3 and rank 3 on spark-dell2 re-checked with
  sha256 -c against their manifests (84 entries each, all pass), then spark-dell1's rank-0, rank-2 and rank-3 dirs were
  deleted (rank-1 and the four manifests kept): free 94 -> 332 GiB.

## 2026-12-12 13:38-20:18 - spark-ergo batch-invariant decode (BI 1-11): exact at max concurrency, KL, speed per piece

Operator go 12-12 (~14:10 via coordinator): make concurrent output equal serial on spark-ergo, as an engine project
(spark-engine-playbook loop), patched and rebuilt on the 4 Dells. Project folder: batch-invariant/ (README, rounds/R1.md
map + unit tests on the shipped code, rounds/R2.md patches + gates, KILL-LOG.md, patches/0001-0011, tools/, logs/,
review/ = both Codex sign-off reviews).

- Engine: spark-ergo-run branch `batch-invariant` on d7f8397 (spark-ergo e3ccaf8 + review conditions). Final image
  **spark-ergo-exl3:bi-a39c146** = d7f8397 + the plugin's Python files at a39c146 (build/Dockerfile.bi; plugin .py hash
  930c3b10 identical on all 4 Dells and the local tree). d7f8397 stays tagged on all 4 Dells.
- Pack and settings as the shipped baseline: Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks @0e4091a2 TP4 (ranks spark-max,
  spark-dell1, spark-dell3, spark-dell2; fabsw1), HBP DSpark 4-bit drafter K=7 (drafts on unless named), profile
  tp4-ring-exl3-250, FP8 KV, prefix caching (retention 8192), async scheduling, max_num_seqs 8, 8192-token chunks,
  through launcher ln-mxk88k7y-6c17e8, API on spark-max's LAN address with the key.
- BI config "bi11" (each flag default off; env added to the shipped profile): SPARK_ERGO_SM121_FP8_GEMV_MAX_M=0 (dense
  CUTLASS W8A8 for every M), SPARK_ERGO_BI_LMHEAD_MM=1 (INT8 LM head by int8_mm for every M <= 64), SPARK_ERGO_BI_ROUTER=2
  (split-K Triton router, steps <= 64 rows), SPARK_ERGO_BI_ATTN=1 (one decode/verify attention form; 3D scratch sized
  8 seqs x 8 rows; fail closed), SPARK_ERGO_BI_SOLO_PREFILL=1 (a step with prompt rows holds one request's chunk),
  SPARK_ERGO_BI_PREFIX_ALIGN=8192 (cache hits on chunk boundaries), MoE exchange as a fixed-order one-shot all-reduce up
  to 64 rows (SPARK_ERGO_DECODE_RS_MIN_TOKENS=0, sparknet capacity/dispatch 10485760), PREFILL_RS/FP8_PREFILL min 65.

Unit tests (row_invariance.py, one GB10, target row alone vs at 3 positions among random rows, M = 1..64 incl. 8 seqs x 8
verify rows; negative control must fail and does): shipped code FAILs on dense (from 9 rows), router (from 2), attention
(segments by batch; sliding 2D/3D switch; 2D fallback), LM head (from 17); bi11 pieces PASS: dense CUTLASS-for-all,
split-K router, attention fixed form, LM head int8_mm, decode MoE, combines. Scheduler test (sched_test.py, vLLM
Scheduler + AsyncScheduler, CPU): 16/16 PASS incl. preemption and fail-closed refusals; without the patches it FAILs.

Live gates (bi11 drafts on 17:57-18:14, drafts off 18:28-18:50):

| gate | drafts on | drafts off |
|---|---|---|
| exact_diag x2 (serial x2, conc2, conc5, same2, same5) | 18/18 + 18/18 | 18/18 + 18/18 |
| api_gates exact | PASS | PASS |
| exact_max: conc8, same8, conc10 (2 queued), 16 staggered; token ids + logprob bits | 42/42 | 42/42 |
| largest decode step formed (scheduler log) | 8 requests, 64 tokens | 8 requests, 8 tokens |
| exact_long: cold, aligned hit, shared prefix, long prefill beside 3 decodes, 3 long at once | PASS | PASS |
| drafts on vs off: serial replies; no-draft concurrent vs drafts-on serial | 10/10; 42/42 | |
| BI attention fallback/raise on any rank; solo-prefill violations | 0; 0 | 0; 0 |

Shipped build on the same tests: exact_long FAIL (6/10 and 5/10 repeats differ, two boots); serial vs 10 concurrent
0/10 token-equal (kl_api).

Fidelity (kl_api.py, held-out passages = the 4,096 positions of the offline KL gate, server prompt logprobs top 20;
deterministic pairs: shipped base-1 vs base-2 and bi9-1 vs bi9-2 bit-identical): shipped vs bi11 top-20 KL mean
0.01764, median 0.00832, p99 0.1317; top-1 agreement 92.68 %; ppl on the true tokens 6.3718 (shipped) vs 6.3713 (bi11).
Decode logprobs: identical drafts on vs off and serial vs 10 concurrent for bi11.

Speed (api_gates bench, T=0, 256 tokens, 3 reps, 1 and 4 streams; one boot each; tok/s):

| run | prose x1 | prose x4 | code x1 | code x4 | count x1 | count x4 | prefill 8192 | prefill 32768 |
|---|---|---|---|---|---|---|---|---|
| base-1 | 31.97 | 67.70 | 36.73 | 74.77 | 38.79 | 78.73 | 2132.6 | 2199.7 |
| base-2 | 31.72 | 72.40 | 36.62 | 78.33 | 38.83 | 81.72 | 2117.6 | 2181.9 |
| bi9-1 | 26.46 | 59.95 | 26.88 | 64.71 | 34.45 | 68.84 | 2084.0 | 2070.9 |
| bi9-2 | 25.90 | 59.65 | 26.41 | 64.85 | 34.27 | 67.55 | 2105.0 | 2166.9 |
| f-bi11-1 | 28.50 | 69.40 | 33.29 | 68.46 | 29.74 | 77.86 | 2136.2 | 2210.5 |
| bi9-gemv8-1 | 25.86 | 61.67 | 35.84 | 63.92 | 26.39 | 67.22 | 2185.5 | 2087.3 |
| bi9-norouter-1 | 29.96 | 66.24 | 38.09 | 72.04 | 29.84 | 71.82 | 2049.9 | 2199.9 |
| bi9-noattn-1 | 26.53 | 60.33 | 26.98 | 65.35 | 34.46 | 67.86 | 2054.5 | 2095.9 |
| bi9-rs-1 | 27.14 | 62.07 | 29.03 | 64.67 | 26.99 | 64.68 | 2134.9 | 2204.0 |
| bi9-nolmhead-1 | 26.88 | 60.68 | 28.01 | 65.75 | 36.03 | 67.56 | 2189.6 | 2164.2 |

Without drafts (no acceptance effect; leave-one-out on bi11, 18:28-20:2x):

| run | prose x1 | prose x4 | code x1 | code x4 | count x1 | count x4 | prefill 8192 | prefill 32768 |
|---|---|---|---|---|---|---|---|---|
| shipped no-draft (17:48) | 22.98 | 54.78 | 22.79 | 55.48 | 22.84 | 56.09 | 2205.8 | 2224.0 |
| shipped no-draft (18:50) | 23.01 | 55.98 | 22.91 | 54.78 | 22.90 | 55.43 | 2204.7 | 2245.3 |
| shipped no-draft (20:09) | 22.97 | 55.31 | 22.90 | 54.94 | 22.86 | 55.51 | 2217.3 | 2246.1 |
| nodraft-bi9-1 | 17.72 | 45.40 | 17.43 | 44.52 | 17.62 | 45.24 | 2222.9 | 2255.6 |
| nodraft-bi11-1 | 22.22 | 50.65 | 22.07 | 50.84 | 22.05 | 51.41 | 1158.1 | 2260.6 |
| nodraft-bi11-2 | 22.00 | 51.83 | 21.69 | 51.22 | 21.89 | 52.15 | 2208.7 | 2241.7 |
| nodraft-bi11-gemv8-1 | 22.48 | 51.42 | 22.39 | 51.02 | 22.43 | 52.81 | 2215.7 | 2256.4 |
| nodraft-bi11-norouter-1 | 21.68 | 51.85 | 21.60 | 51.10 | 21.59 | 52.57 | 2219.0 | 2255.4 |
| nodraft-bi11-noattn-1 | 22.19 | 51.64 | 22.15 | 51.13 | 22.13 | 52.65 | 2202.9 | 2244.7 |
| nodraft-bi11-rs-1 | 22.16 | 51.70 | 22.15 | 50.76 | 22.13 | 52.19 | 2221.7 | 2243.2 |
| nodraft-bi11-nolmhead-1 | 22.51 | 52.38 | 22.40 | 51.81 | 22.40 | 52.95 | 2181.9 | 2245.7 |

- Cost of the whole BI build without drafts: x1 21.7-22.2 vs 22.8-23.0 tok/s (-3 to -6 %), x4 50.7-52.2 vs 54.8-56.1 tok/s (-5 to -10 %); bi9 (persistent router) was -23 to -24 % (x1) and -17 to -21 % (x4). Each piece alone gives back 0-3 % (gemv8 = dense back to the
  shipped GEMV <= 8 rows; norouter = cuBLAS router; noattn = shipped attention forms; rs = shipped MoE exchange; nolmhead =
  shipped LM head), within about ±2 % run-to-run.
- With drafts the numbers move with the output text (drafting acceptance) as much as with the kernels: bi11 changes the
  text vs shipped (the numerics differ), so per-workload rows are not a kernel comparison; the shipped build itself
  measured code x1 30.8 and 36.7 tok/s in two boots. bi9 (vLLM persistent router) was 12-17 % below shipped at x4; the router kernel
  screen found it (218 us vs 28 us per call) and BI 11's split-K router (35-39 us) brought x4 back to 68-78 tok/s.
- Prefill: bi11 8K/32K 2136/2211 tok/s drafts on vs shipped 2118-2133/2182-2200 (one 8K outlier, 1158 tok/s, in the
  first no-draft bi11 boot: first prompt after boot).
- vs dgpp (HBP 3.08 pack, different weights; 12-11 suite): decode x1 32.5-38.1, x4 77.3-79.4 tok/s; prefill 760/777
  (8K/32K). bi11 prefill is 2.8x dgpp; bi11 decode x4 68-78 vs dgpp 77-79.

Process notes (KILL-LOG): first fixes (16-row GEMV slices for dense, INT8 GEMV passes for the LM head) re-read weights
per 16 rows and were replaced; one boot (14:36) went down after its speed bench with logs lost (not reproduced; jobs now
keep logs); 14:58 a stale server answered the health check (jobs now stop and verify first); 18:14-18:24 three boots
failed: a concurrent 284 GB copy to spark-max stalled dockerd writeback and left a stale rank-0 name reservation (cleared
after the copy; rank 0 ran as spark-ergo-r0b for the last job). Codex reviews: round 1 (1 critical, 3 high) -> BI 8;
round 2 (1 high, 3 medium) -> BI 10; the scheduler test found an empty-prompt-step throughput bug -> BI 10.

## 2026-12-13 09:05-12:44 - Mia AI Lab's Ergo 1.1T TensorFold recipe on the 4 Dells vs spark-ergo bi11 / shipped (and dgpp 12-11)

Operator go 12-13 ~09:05: stage and measure Mia's new Ergo release like for like. Folder: mia-tf/ (review-mia-ergo.md +
review-engine-notes.md, launch/, suite.sh, compare*.sh, logs/).

- Recipe MiaAI-Lab/Ergo-1.1T-DGX-Sparks @c488d86 (repo created 12-09); engine TensorFold ashhart @bf1a2eb2 + 55 patches
  (Zig 0.17.0, CUDA 13.3, TensorFold 1.3.8), image tensorfold-ergo-spark:1e2251bf7376 built from her Dockerfile on
  spark-dell3 (BUILD DONE 09:27:49) and loaded on all 4. Pack Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw @c4241de6 (ExLlamaV3 1.7.1,
  mul1 codebook, experts 2.5 bpw, dense 5, head 6; 337 GiB): library dl 09:10-10:08 (dl-ergo-mia-v2.sh, hf cache verify,
  INDEX row), copied to spark-max ~/.cache/huggingface (sha256 of 74 LFS files vs blob names OK 10:23). Drafter
  Amazon-FMR/Ergo-dspark @dd6ea892 (BF16; her engine quantizes it q4/fc-q8, adaptive K 3-8).
- Serving as her start.sh: TP4, ranks spark-max (rank 0, weights local) + spark-dell1/3/2 (weights over spark-max's existing
  read-only NFS export, docker NFS volumes), Q5 Hadamard KV (11.29 GiB/rank), 512K x 4 slots, dspark on, PREFILL_SHARE
  0.68, MEMORY_RESERVE 6.5 GiB. Our changes (review conditions): API key + spark-max LAN :8000, CX-7 port 0 for NCCL/RoCE
  (TCP on the port-1 subnet is firewalled on spark-max), per-rank HCA names (spark-dell1 mlx5_0,mlx5_2), AUTO_DOWNLOAD off.
  Launcher ln-mxm23i1l-f8e508. Boot 540-564 s (rank-0 load 353 s for 86.4 GiB).
- spark-ergo: bi11 = image bi-a39c146 with the bi11 flags (12-12 entry); shipped = d7f8397 as shipped; both launcher
  ln-mxk88k7y-6c17e8, Mia 2.50 mcg pack, HBP 4-bit dspark K=7, 512K, 8 seqs.
- Client (all stacks): tools/api_gates.py bench from manager, streamed, distinct prompts per stream, 256 tokens, median of
  3 reps; T=0 and T=1.0, every request with top_k 20 (her sampling setting), thinking = server default (on). Prefill:
  cold with a nonce, filler sized to her table's prompt tokens (4K-64K x2 reps, 128K/256K x1). Exact: exact_max.py
  (text mode for TensorFold, which refuses logprobs). Needle: WikiText-103 train head, 477,449 tokens, depth 0.5,
  thinking off. One boot per row; no other load except where noted.

Decode tok/s (aggregate; x1 / x2 / x4):

| T=0.0 tok/s | prose x1 / x2 / x4 | code x1 / x2 / x4 | count x1 / x2 / x4 |
|---|---|---|---|
| Mia TF (10:32) | 33.9 / 51.6 / 79.2 | 40.4 / 56.9 / 77.7 | 36.8 / 55.5 / 86.1 |
| Mia TF (11:50) | 32.8 / 51.7 / 76.9 | 40.4 / 54.2 / 79.8 | 38.4 / 73.1 / 78.2 |
| spark-ergo bi11 (11:05) | 28.7 / 44.9 / 69.5 | 33.8 / 49.8 / 70.4 | 29.9 / 50.1 / 78.1 |
| bi11 + Mia's BF16 drafter (12:05) | 26.7 / 41.5 / 65.9 | 30.8 / 45.4 / 66.5 | 29.3 / 47.0 / 73.8 |
| spark-ergo shipped (11:21) | 33.6 / 47.2 / 69.8 | 30.9 / 60.9 / 76.6 | 31.1 / 55.0 / 80.2 |
| bi11 (09:35, pack copy writing) | 27.7 / 41.2 / 68.3 | 33.1 / 46.1 / 68.2 | 32.0 / 49.9 / 76.8 |

| T=1.0 tok/s | prose x1 / x2 / x4 | code x1 / x2 / x4 | count x1 / x2 / x4 |
|---|---|---|---|
| Mia TF (10:32) | 30.2 / 48.6 / 68.1 | 35.6 / 50.8 / 71.0 | 33.9 / 53.3 / 78.5 |
| Mia TF (11:50) | 33.9 / 47.6 / 65.7 | 33.6 / 52.1 / 70.7 | 35.6 / 58.6 / 76.0 |
| spark-ergo bi11 (11:05) | 28.2 / 42.4 / 67.0 | 32.2 / 47.3 / 69.5 | 30.4 / 47.4 / 73.4 |
| bi11 + Mia's BF16 drafter (12:05) | 27.1 / 41.3 / 62.5 | 27.8 / 45.4 / 66.4 | 29.7 / 46.9 / 66.4 |
| spark-ergo shipped (11:21) | 27.2 / 50.5 / 69.0 | 35.1 / 52.0 / 71.8 | 34.6 / 61.8 / 76.3 |
| bi11 (09:35, pack copy writing) | 27.9 / 40.6 / 61.7 | 29.3 / 45.3 / 70.0 | 32.4 / 43.9 / 69.8 |

Prefill tok/s (TTFT s), cold, token-matched to her table:

| prompt tokens | Mia TF tok/s (TTFT s) | bi11 tok/s (TTFT s) | shipped tok/s (TTFT s) |
|---|---|---|---|
| 4,170 | 1,663 (2.5) | 2,033 (2.0) | 2,012 (2.1) |
| 8,266 | 1,990 (4.2) | 1,770 (4.8) | 1,995 (4.1) |
| 32,843 | 1,968 (16.7) | 2,211 (14.9) | 2,170 (15.1) |
| 65,609 | 1,903 (34.5) | 2,166 (30.3) | 2,181 (30.1) |
| 131,147 | 1,683 (77.9) | 2,028 (64.7) | 2,057 (63.8) |
| 262,219 | 1,362 (192.6) | 1,770 (148.2) | 1,824 (143.8) |

Her claims (T=1.0, top_k 20, thinking on, sparkDash): prose 34.6 / 50.7 / 65.6 (x1/x2/x4); prefill 2,034 / 1,992 /
1,887 / 1,768 / 1,572 / 1,285 at 4K/8K/32K/64K/128K/256K. Ours: prose 30.2-33.9 / 47.6-48.6 / 65.7-68.1; prefill
reproduces within 7 % at 4K-8K and beats it by 4-8 % from 32K up.

| Gate | Mia TF | spark-ergo bi11 | shipped spark-ergo |
|---|---|---|---|
| exact_max: serial repeat; drafts off; 8 at once; 8 copies; 10; 16 staggered | 6/10; 0/10; 1/8; 0/8; 0/10; 0/16 (7/62) | 52/52 (+ 52/52 with Mia's BF16 drafter) | 3/10; -; 0/8; 0/8; 0/10; 0/16 (3/52) |
| needle 477,449 tokens (her 512K per stream) | found, TTFT 495.2 s | found, TTFT 342.2 s | not run |
| server logprobs (KL via API) | refused (HTTP 400, Ergo backend) | yes | yes |

- Mia's engine decodes faster than spark-ergo bi11: T=0 x1 +14-23 % (prose 33.9 vs 28.7, code 40.4 vs 33.8), x4
  +10-14 % (prose 79.2 vs 69.5); at T=1.0 +4-20 %. Against shipped spark-ergo the lead is smaller and mixed (x4 prose
  79.2 vs 69.8, code x2 56.9 vs 60.9). bi11 with her BF16 drafter is 2-9 % slower than bi11 with the HBP 4-bit drafter,
  so her decode lead is her engine, not her drafter.
- spark-ergo prefills faster: bi11 +12-30 % from 32K up (262K: 1,770 vs 1,362 tok/s; TTFT 148 vs 193 s), shipped
  +10-34 %; her 8K row is the exception (1,990 vs 1,770 bi11).
- Her engine is not batch-invariant: replies change on a repeat of the same request alone, drafts on and off, and with
  concurrency (her Ergo path keeps no prompt cache, so the repeats differ in decode: learned draft depth/trees; see
  mia-tf/variance-map.md), first differences 13-128 characters into the reasoning (near-ties). Her "deterministic" quality check is
  one fixed run. bi11 is the only stack here whose output does not depend on load.
- dgpp not measured today: its HBP 3.08 pack is no longer in any rank's HF cache (preflight: checkpoint missing on all 4,
  12:22). Cause: the operator-approved deletion of 12-11 08:39:58 (decision (b)/(d), "Yes" at 08:32; sha256 of all 109
  files matched tank first, manifests logs/hbpverify/). The library copy is intact (tank Amazon/hub, 405G via the shared
  blob store). No Dell has room to restage it today (dell1 37 G free). Its 12-11 suite (different settings: T=0.7, 2K-136K prefill, 186K
  ceiling): T=0 decode x1/x2/x4 prose 38.1/53.6/78.3, code 32.5/53.9/77.3, count 35.0/52.0/79.4; prefill 707-777 tok/s;
  needle 136K not found; exact concurrency PASS (5 prompts).

Fidelity of her v2 pack (offline, same 3-pack gate as 12-11: gate_packs.py new layout `miav2` = Mia expert names +
EXL3 wqkv split by the q/k/v overlay, parts read from whichever shard holds them; ExLlamaV3 ergo fork 1.6.8; NGC
pytorch:26.07, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG; shared autotune cache md5 cca2d429 unchanged;
spark-dell3, pack over the NFS volume; warm-up 12:25, r1 12:31, r2 12:37; r1 == r2 bit-identical over 17,297 positions):

| Pack | held-out passages (n 4,096): KL mean / median / p99 / top-1 / ppl | model-written (HBP, n 13,201): KL mean / median / p99 / top-1 / ppl |
|---|---|---|
| ours 2.5 | 0.05864 / 0.02907 / 0.3796 / 88.09 % / 6.4202 | 0.26888 / 0.00930 / 3.2216 / 85.14 % / 1.8844 |
| Mia 2.50 (mcg) | 0.04136 / 0.01816 / 0.2594 / 89.92 % / 6.2988 | 0.20175 / 0.00524 / 2.8262 / 87.42 % / 1.7649 |
| **Mia v2 2.5 (mul1)** | **0.03554 / 0.01583 / 0.2486 / 89.99 % / 6.2716** | **0.16851 / 0.00419 / 2.2512 / 88.71 % / 1.7181** |
| HBP 3.08 | 0.02084 / 0.00906 / 0.1720 / 92.68 % / 6.2684 | 0.12262 / 0.00246 / 1.6735 / 90.70 % / 1.4605 |

Reference (MXFP8) ppl: passages 6.2871, model-written 1.5781. v2 by category (KL / top-1): chat 0.23636 / 85.09 %,
code 0.15495 / 89.23 %, code_edit 0.14121 / 88.48 %, math 0.11021 / 93.11 %, tools 0.08772 / 92.93 %, writing
0.23658 / 85.11 %. The v2 pack is 14 % (passages) and 16 % (model-written) lower KL than her 2.50 pack at the same
bpw class and smaller files (337 vs 363 GiB), still 1.4-1.7x HBP 3.08's.

Process notes: 09:31 I started the first bi11 job twice (a tee into a missing log folder hid the first); both stopped
by PID within a minute, one restarted. 09:35-10:23 the pack copy wrote to spark-max (150 MB/s cap) during the first bi11
run (marked; rerun at 11:05 without it). 10:01 a second bi11 job reused run tags; the first run's prefill files were
renamed before being overwritten. 12:01 the first gate attempt failed (wqkv parts split across shards in v2); fixed.

## 2026-12-13 14:55-17:00 - TensorFold Ergo exact mode (TF_ERGO_EXACT): build, no-code check, in-engine row-invariance check

Image `tensorfold-ergo-spark:da91c9302005` = her recipe @c488d86 Dockerfile + `mia-tf/patches/engine-exact/0001-0008`
(the 55 patches, then P0-P5 + harness), built on spark-dell3 14:55-15:02:48 (7 min, first compile clean), shipped to
spark-max/dell1/dell2 by docker save | gzip | load (41-49 s each; Dirty peak 0.24 GB, Writeback 0). Pack Mia v2 2.5 bpw
@c4241de6, TP4 on the 4 Dells, same launcher wrapper and containment as her stock runs.

No-code check, her stock image 1e2251bf7376 (launcher ln-mxm23i1l-f8e508, 14:55 boot; `mia-tf/nocode_check.py`;
3 prompts x 10 serial requests, T=0, 160 tokens):

| | prompt 0 | prompt 1 | prompt 2 |
|---|---|---|---|
| drafts off (`"draft": false`) | 1 distinct of 10 | 1 of 10 | 1 of 10 |
| drafts on | 6 of 10 (first diff char 27) | 5 of 10 (char 13) | 4 of 10 (char 18) |

One stream without drafts is run-to-run exact as shipped; with drafts the adaptive depth/tree changes the verify shapes.

Row-invariance check (`TF_ERGO_ROWINV`, `mia-tf/rowinv-run.sh`, `chain-rowinv.sh`): rank 0 runs the check after
Engine.init and exits; 3 wikitext-103 texts of 700 / 2,600 / 5,200 tokens (`logs/rowinv-ids.json`, tokenized by the
server), 4 slots, mode nodraft; rows compared bit for bit on final-norm hidden state, rank-0 F32 logits shard and argmax.
Each run ~10 min (load ~520 s). Rank 0's exit code is 70 in every run (tp fail-fast fires when the followers close after
Op.stop); the PASS/FAIL line is the result.

| run | arm 2 verify windows (576) | arm 3 neighbors (768) | arm 4 mixed head (384) | arm 5 run to run (96) | neg. control | result |
|---|---|---|---|---|---|---|
| x0 TF_ERGO_EXACT=0 | 576 | 768 | 384 | 0 | 3/3 | FAIL |
| x1 TF_ERGO_EXACT=1 | 0 | 0 | 0 | 0 | 3/3 | **PASS** |
| x1 graphs off (TF_ERGO_NO_GRAPH=1) | 0 | 0 | 0 | 0 | 3/3 | PASS, ref hashes = x1 |
| loo-p0 (tree, q8 fast decode back on) | 384 | 672 | 288 | 0 | 3/3 | FAIL |
| loo-p1 (1-row dense on its own kernel) | 576 | 768 | 384 | 0 | 3/3 | FAIL |
| loo-p2 (router: cuBLASLt above 1 row) | 0 | 24 | 12 | 0 | 3/3 | FAIL |
| loo-p3 (expert kernel ladder by rows) | 576 | 768 | 384 | 0 | 3/3 | FAIL |
| loo-p4a (verify attention kernel) | 576 | 672 | 288 | 0 | 3/3 | FAIL |
| loo-p4b (split counts by streams/context) | 0 | 768 | 384 | 0 | 3/3 | FAIL |
| loo-p5 (BF16 top-k=1 for greedy rows in mixed steps) | 0 | 0 | 8 | 0 | 3/3 | FAIL |

All seven pieces are needed. Without p0-p4b the rows differ in hidden state and logits but mostly keep the same argmax
(near-ties decide when replies part); without p5 the chosen ids differ outright in mixed steps (long text, e.g. 1120 vs
40505), since the BF16 draw is not the F32 argmax. p2 shows only on the long text's neighbor steps. Graphs on/off give
the same reference rows (hashes 9702ff7c5673048b, ec7c39201fae78e8, 633ad4acd70d19b4).

## 2026-12-13 16:56-19:41 - TensorFold Ergo exact mode served: live exact tests and speed vs her stock image

Launcher ln-mxm23i1l-f8e508 (her docker run + containment), pack Mia v2 2.5 bpw @c4241de6, BF16 DSpark, 4 x 524,288.
Four boots alternated by `mia-tf/measure-exact.sh`: e1-exact 17:05, e1-stock, e2-exact, e2-stock (each healthy after
~540 s). Exact = image da91c9302005 + `TF_ERGO_EXACT=1` on every rank (rank 0 logs all 7 pieces, tree and q8 fast
decode forced off); stock = image 1e2251bf7376, no extra env. Same client as 12-13 morning (api_gates bench: 256 tokens,
3 reps, median; top_k 20 on every request; T=0 and T=1.0). Launcher restored to stock (no image/extra.env files) and
stopped 19:41; Dells clean 19:43.

Live exact tests (e1 boots; exact_max and exact_long in text mode, the engine refuses logprobs):

| | exact_max (serial2 / drafts off / conc8 / same8 / conc10 / conc8x2) | exact_long (17K-token prompts, 13 replies) |
|---|---|---|
| exact | **62/62 PASS** (10, 10, 8, 8, 10, 16 all equal) | **PASS** (0 differ) |
| stock | 2/62 FAIL (serial2 2/10, drafts off 0/10, conc 0) | FAIL (3 differ: three-long L0 char 33, serial S1 char 42, S2 char 165) |

No prompt cache on either (cached 0 on every request).

Decode cost (`mia-tf/exact_table.py` -> `logs/exact-vs-stock-table.md`; tok/s total, mean of the two boots, change = mean of
prose/code/count with range):

| setting | x1 | x2 | x4 |
|---|---|---|---|
| drafts off, T=0 | -4.1 % (-3.8..-4.2) | -2.8 % (-2.2..-3.6) | -4.7 % (-4.2..-5.1) |
| drafts off, T=1.0 top_k 20 | -4.0 % (-3.8..-4.4) | -3.8 % (-3.2..-4.6) | -5.3 % (-5.2..-5.6) |
| drafts on, T=0 | -8.3 % (-6.9..-10.7) | -10.8 % (-8.9..-13.4) | -6.8 % (-5.2..-9.3) |
| drafts on, T=1.0 top_k 20 | -5.8 % (-3.9..-8.4) | +1.8 % (-2.0..+8.0) | +0.9 % (-6.4..+10.7) |

Prose, exact vs stock: drafts on T=0 32.7/48.9/75.2 vs 36.6/53.7/79.9; drafts off T=0 22.0/35.0/52.7 vs 22.9/36.3/55.5.
Boot-to-boot spread: exact under 2 % everywhere; stock drafts-on up to 17.5 % (prose x1 T=0 39.6 vs 33.7; code x1 35.0
vs 39.4) from its adaptive draft depth/tree.

Prefill (cold, 1 stream, tok/s, e1 boots): exact 1871 / 1997 / 2032 / 1918 / 1683 / 1358 at 4K / 8K / 33K / 66K / 131K /
262K; stock 1853 / 1985 / 2022 / 1910 / 1677 / 1357 -> unchanged (within 1 %). (Morning stock 4K was 1663.)

Against spark-ergo bi11 (12-13 morning, Mia 2.50 pack): drafts on T=0 TF-exact +13.9 / +2.4 / +12.7 % at x1 (prose /
code / count) and +8.2 / +5.5 / +0.8 % at x4; drafts off prose x1 22.0 vs 22.00-22.22 (level), x4 52.7 vs 50.65-51.83
(+2-4 %). bi11 prefills faster past 8K: +9 % at 33K, +13 % 66K, +20 % 131K, +30 % 262K. Pack fidelity: v2 KL 0.0355
vs Mia 2.50 0.0414 (held-out). Recommended stack: TF-exact + Mia v2 pack; spark-ergo bi11 for long-prompt prefill.
