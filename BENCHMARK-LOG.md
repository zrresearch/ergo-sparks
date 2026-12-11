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
