# Ergo on 4 Sparks: Phase 0 step 0 inventory

Written 2026-12-10 (manager clock; UTC was already 12-11) by a read-only inventory agent. Scope: no engine edits,
no builds, no GPU jobs, no launcher or container changes. Sources are cited after each claim: a file path, a git
commit, a PR number or a URL. "Checked" means I read it today; "estimate" means arithmetic I did with the
assumptions stated.

Target nodes: spark-max, spark-dell1, spark-dell2, spark-dell3 (fabsw1). Our model: `zrresearch-Ergo-exl3-2.5bpw`
(Amazon-FMR/Ergo-mxfp8 @badd2eca, ExLlamaV3 1.6.8 `ergo` fork @ae2f737, 2.5 bpw, head 6 bpw, mul1 codebook).

## Summary

- **Upstream TensorFold does not serve Ergo on CUDA today.** It has Ergo's CUDA operators, the family config and
  TFQ5 (not EXL3) relu2 expert kernels, all checked on synthetic data only, and says the forward pass and lane
  wiring come "in a later change". Full Ergo forwards exist only in the Metal (mlx_tf) and Vulkan (vulkan_tf)
  side engines, for TFQ weights. So the port is real work, but much less than from scratch: kernels, config, the
  EXL3 routed-expert machinery, the multi-rank (GLM native) machinery and CUDA DSpark drafters are all upstream.
- **Build on upstream HEAD, not on our `ajensenwaud/TensorFold` fork** (main e7c523e, stopped 2026-10-11). This is
  the Ornith lesson again: the fork has none of the Ergo work.
- **No official format fits 4 Sparks.** The smallest Amazon release (MXFP4) is 583.1 GiB; vLLM and SGLang load only
  MXFP4, MXFP8 and BF16. Neither loads EXL3.
- **Two community builds matter.** (1) `HawkBearPig/dgpp`, a C++/CUDA engine for Sparks, serves Ergo EXL3 on 4
  Sparks over RoCE with DSpark, claiming 32-53 tok/s at one stream. It is a ready baseline to measure against.
  (2) Mia-AiLab released `Ergo-1.1T-EXL3-4x-DGX-Sparks` (2.50 bpw, experts only, BF16 rest, 363 GiB), claiming
  KL 0.0137 vs BF16 on her held-out set. There is no public engine recipe for it.
- **Our fit (estimate):** about 92.6 GiB loaded per rank, about 11 GiB room after TensorFold's 12.2 GiB reserve.
  That is 2 streams at 256K with BF16 KV, or 5 with FP8 KV. With a DSpark drafter sharded over the 4 ranks, 2
  streams at 256K with BF16 KV.
- **Disk:** spark-max (61 GB free) and spark-dell2 (64 GB free) cannot hold another full copy (352 GB). spark-dell2
  already has the model.
- **Recommendation:** port into upstream TensorFold (option b). Before that, stage dgpp with HawkBearPig's pack as a
  measured baseline (option d1), and score Mia's pack and ours with the same KL gate. Rough engine effort:
  45-80 h without a drafter, plus 15-25 h for DSpark.

## 1. Upstream TensorFold at HEAD

**Which repository.** `https://github.com/ashhart/TensorFold` is the canonical one. It is the `origin` of
`~/research/mia-recipes/upstream/tf`, and Mia's recipes pin it: 13 references to `github.com/ashhart/TensorFold`
in ~/research/mia-recipes. Our ripplespark recipe also pins it: `~/research/ripplespark-4dgx/scripts/config.sh`
TF_REPO, v1.2.3 @6ec5fa4c. Our engine fork `~/research/learning-spark-builds/engine/tensorfold` has
`ajensenwaud/TensorFold` as origin, and its main is e7c523eb (2026-10-11 09:24 +0100). That is the stale fork from
the Ornith lesson (`references/lessons.md`, "Inventory the canonical upstream").

**HEAD after `git fetch --all --prune` (today):** `origin/main` = **609a9e93a2699fba9db941cf5f6cdaa98342e546**,
2026-12-11 04:36:18 UTC, "changelog: #7529 under Unreleased"; 18,269 commits. The local `main` checkout is still
cf31ae4d (2026-12-10 04:56 UTC). It was not moved: everything below was read from `origin/main` with
`git show` / `git ls-tree`.

**What upstream has for Ergo.** 41 commits mention Ergo (`git log origin/main -i --grep=ergo`).

| Part of Ergo | CUDA (main engine, `zig/`) | Metal `engines/mlx_tf` | Vulkan `engines/vulkan_tf` |
|---|---|---|---|
| Family config (published field names, refusals by field name) | yes: `zig/src/families/ergo/{config,serving_config,parallel,mxfp4}.zig` (#6768 00ca4d0b, 12-07; marked synthetic-only 950238ac) and `zig/src/cuda/ergo*.zig` (#6037) | yes | yes (#6042, #6190) |
| relu2 (squared ReLU) | kernel `ergo_relu2_bf16_k` (`zig/kernels/cuda/ergo.cu`), sNaN guard a1c40794 | yes | yes |
| Sigmoid router with selection bias, routed scaling, the reference's rounding order | kernel `ergo_sigmoid_topk_router_k` | yes (#6091) | yes (#6118) |
| Sandwich norms + learned residual gate ("spherical residual") | kernel `ergo_residual_norm_f32_bf16_k` (FP32 residual) | yes | yes |
| q/k RMSNorm + interleaved RoPE (SWA layers) / NoPE + qk_scale (global layers) | kernels `ergo_qk_norm_interleaved_rope_k`, `ergo_qk_norm_nope_k`; rounding table in `docs/models/ergo.md` | yes | yes |
| SWA-512 / global attention itself, KV cache | **no** Ergo forward on CUDA | yes (`model_ergo_forward.zig`) | yes (`model_ergo.zig`) |
| Per-expert output RMSNorm + weighted top-k sum | kernel `ergo_expert_rmsnorm_weighted_sum_bf16_k` | yes | yes |
| Expert weights | **TFQ5** two-projection relu2 MoE (`zig/src/cuda/tfq5_moe_ergo.zig`, `has_gate` flag, `MoeActMode.relu2`). TFQ5 is TensorFold's own LUT trellis (`zig/src/core/tfq5_format.zig`: "Weyl-Golden-Angle Gaussian Trellis"), not EXL3 | TFQ trellis, mixed 2.5/3.0/3.5 bpw (#6023) | TFQ trellis (#6022) |
| EXL3 experts for Ergo | **no.** The generic CUDA EXL3 grouped experts (`zig/src/cuda/exl3_experts.zig`) are gate/up SwiGLU modes only (act_mode 0-3: SwiGLU, OAI SwiGLU, softcaps), but `runSlots` returns per-slot FP32 outputs and leaves the routing-weight reduction to the caller, which fits Ergo's per-expert norm | Python EXL3 quant tooling only (`tools/exl3_quant/test_ergo_metal.py`: Ergo tensor planning) | no |
| TP across Sparks | no Ergo placement. Multi-rank CUDA exists per family: GLM native (`TF_GLM_RANK/WORLD`, world up to 16, RoCE gathers; `docs/multi-rank-receipts.md`; TP=4 receipt aea4d785, 12-08), Nemotron (`TF_NEMOTRON_RANK/WORLD`), DeepSeek V4.1 (Mia's 4x recipe). Upstream `ricursive` is TP2 only (`zig/src/families/ricursive/tp2*.zig`); our TP4 for it is our own patch 0010 | 2-Mac 176/80 expert split plan, synthetic only (`parallel.zig`) | no |
| DSpark drafter | config metadata only ("DSpark configuration describes metadata; it does not enable a drafter", `docs/models/ergo.md`). CUDA DSpark exists for other families: `zig/kernels/cuda/{ernie5_5,inkling2}/dspark.cu`, `zig/src/families/deepseek_v41/dspark_gpu*.zig` | Ergo-dspark block-8, bit-exact verify (#6322, merged) | `vulkan_tf/src/dspark.zig` (generic) |

Upstream's own words on CUDA:
- "a complete native serving opener and forward pass are not included in this port" (`docs/models/ergo.md`).
- "Not yet in: the native forward and lane wiring, so the server does not serve Ergo on CUDA yet... and a run on the
  real checkpoint" (PR #6037 body, merged 2026-12-09).
- CHANGELOG line 185: "serving through the server comes in a later change".
- `docs/supported-models.md` has no Ergo row.

**Open PRs and branches with Ergo** (`gh pr list -R ashhart/TensorFold --search ergo`, branch list after fetch):
- #6749 `feat/mlx-ergo-m5u-w8-tfq6` (draft, ashhart, 2026-12-07): M5 Ultra, TFQ6, Metal only.
- #6447 (draft): a qwen4 Metal TFQ6 change, not Ergo.
- Issue #7440 (open): Metal TFQ5 MoE down-projection fixes.
- No open PR or branch adds the CUDA Ergo forward. Watch for it: #6037 promises it.

**Upstream EXL3 on CUDA (relevant for our pack).** EXL3 dense linears and grouped routed experts are in the
native engine since 1.1.0 (#740, #741, #806, #837). GLM-5.3-Flash and DeepSeek V4.1 run their routed experts
through them, and `qwen3_5` and `ricursive` serve EXL3 packs (`docs/recipes/exl3.md`,
`docs/recipes/exl3-universal-experts.md`). All three codebooks (3inst, mcg, mul1) and per-tensor widths 1-8 are
read in place. Upstream's words: "Another family needs a loader for its EXL3 tensors before it can serve a
checkpoint" (`docs/recipes/exl3.md`).

**Reserve rule at HEAD:** `zig/src/native/cuda_memory.zig` `reserveBytes`: on unified memory,
max(4 GiB, MemTotal / 10), override `TENSORFOLD_MEMORY_RESERVE_GIB` (>= 2). This is unchanged from the playbook.

## 2. Official Ergo releases and other engines

### Amazon on Hugging Face

Checked with `huggingface.co/api/models?author=Amazon-FMR` and each repo's commits and tree:

| Repo | Format | Size | Revisions (newest first) | Notes |
|---|---|---|---|---|
| Amazon-FMR/Ergo | MXFP4 experts, BF16 rest, FP32 embedding/head | 626.1 GB = 583.1 GiB, 65 shards | 6c3135eb (12-04 README), 746d7568 (eval yaml), 5a0877b7, db7a1319 (do_sample), 368c8664, **5700ec7d** (12-01 release) | The memory note's revision 5700ec7d is the release; later commits are card/eval/generation-config only by title |
| Amazon-FMR/Ergo-mxfp8 | MXFP8 experts | 1167.3 GB = 1087.1 GiB, 65 shards | b6194d88 (12-02 do_sample), 9106ec39 (revert), 81b2d1d9, 4d181f4d, **badd2eca** (release, our source) | Checked: the weights at main equal badd2eca (sha digest of all safetensors LFS oids identical; config.json and chat_template.jinja unchanged; README and generation_config.json changed) |
| Amazon-FMR/Ergo-bf16 | BF16 | 2215.8 GB = 2063.6 GiB | 173c7520 (12-02), ..., f47e685e (release) | Base of every community quant below |
| Amazon-FMR/Ergo-dspark | BF16 drafter | 6.48 GB = 6.0 GiB, 1 file | **dd6ea892** (12-01, only commit) | In library (INDEX row) |

Generation config at main: `do_sample: true`, temperature 1.0, top_p 0.99, eos [1, 248], max_new_tokens 131072
(`Ergo-mxfp8/raw/main/generation_config.json`).

**DSpark drafter** (`Ergo-dspark` config.json and README @dd6ea892):
- Architecture `DSparkDraftModel` (model_type qwen3): 5 decoder layers, hidden 8192, intermediate 16384 (SiLU),
  GQA 64/8 heads, head_dim 128.
- Every layer is sliding-window with a 32,768-token window. It taps target layers 1, 16, 31, 46 and 61, drafts
  blocks of 8, and has a rank-256 Markov confidence head.
- It uses the target's FP32 embedding (vLLM #71117). Its 262,144-token vocabulary has no separate LM head file.
- What it needs from a runtime: the target's hidden states at those 5 layers (on every rank under TP, since the
  residual is replicated), a block-verify path, and its own small KV cache.
- **Does it need NVLink multicast?** No. The drafter is ordinary dense attention and MLP. SGLang's cookbook runs it
  across 2 DGX Stations over 400G RDMA ("All-Reduce EP ... avoids symmetric-memory buffers", block size 3 there;
  `docs/cookbook/autoregressive/Amazon/Ergo.mdx` lines 73, 279, 409-415). vLLM's GB200 presets run with
  `NCCL_NVLS_ENABLE=0` (saved recipe page). What does need NVLink/IMEX symmetric memory is the expert path, not the
  drafter: DeepGEMM MegaMoE in both engines (SGLang cookbook line 280). The drafter's TP4 traffic on the Sparks is
  ordinary all-reduces.
- Community copies: `HawkBearPig/Ergo-dspark-EXL3-4bit` (1.8 GiB), `Firworks/Ergo-dspark-GGUF`,
  `jucee/Amazon-Ergo-DSpark`.

Bedrock: `global.amazon.ergo-1.0` / `us.amazon.ergo-1.0` (memory note ergo-4-sparks). This is the full-precision
baseline the operator approved. No AWS credentials were on manager as of 12-01.

### vLLM

- Main has Ergo: #71117 "[Model] Add Ergo support", merged 2026-12-04, merge commit d6ee23fd. Code is in
  `vllm/models/ergo/` (nvidia model, MegaMoE, specialized decode incl. a drafter path). Follow-ups merged 12-07..12-11:
  #72238, #72370, #72751, #72980, #73175, #72928, #73402. vLLM main HEAD today is 907669cb (2026-12-11 04:56 UTC).
- **Not in a release:** `vllm/models/ergo/__init__.py` is absent at tag v0.35.0 (2026-12-08). The recipe page
  says "Requires vLLM >= nightly" and the image is `vllm/vllm-openai:amazon-fmr-ergo` (multi-arch, x86_64 and arm64)
  (`recipes.vllm.ai/Amazon-FMR/Ergo.md`, fetched today; #71118). The day-0 image named in our memory note,
  `inferactinc/dev:aag-ergo1-day0-arm64-cu13-7fd7b0f`, was on the 12-01 recipe page (saved copy
  `scratchpad/ergo/vllm-recipe.html`) and is replaced by the official tag.
- Formats: MXFP4 and MXFP8 as released, and BF16 quantized to MXFP8 at load. Expert backends: DeepGEMM (MXFP8),
  Marlin (MXFP4/MXFP8, also Hopper), Triton (BF16) (#71117 body).
- No EXL3, GGUF or 2-3 bit expert path: the vLLM tree has no exl3/trellis/qtip quantization;
  `kernels/linear/mixed_precision/exllama.py` is the GPTQ ExLlama kernel.
- DSpark: "method":"dspark", 8 tokens, probabilistic drafting with block verification.
- No Spark/GB10 preset. Presets: H200, B200 (open #73390), B300, GB200, GB300, and ROCm/XPU PRs open.

### SGLang

- Model support is **not merged on main**: #54467 and #54692 "Day-0 support" are open, along with MegaMoE,
  FlashInfer and AMD PRs. Main HEAD today is 0eb2d0ec (2026-12-11 05:13 UTC).
- Merged on main: the cookbook (#54468), CLI command files, and generic DSpark kernels
  (`python/sglang/kernels/ops/speculative/dspark/`).
- Serving uses the `lmsysorg/sglang:ergo` image.
- Formats are MXFP4/MXFP8/BF16. The smallest documented cluster is 2x DGX Station with host-backed experts. That
  trick does not help a Spark, where host memory and GPU memory are the same 128 GB.

### Community builds (records only; I read no recipe beyond its README)

From an HF search for "Ergo"; sizes are from each repo's file list:

| Repo (revision) | What | Size | Runs on 4 Sparks? |
|---|---|---|---|
| Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks (0e4091a2, 12-05) | EXL3 2.50 bpw routed experts only (README: 315.73 GiB experts + 47.50 GiB BF16 rest = 363.24 GiB). Her card claims KL 0.0137 (median 0.0013, p99 0.151), top-1 96.47%, ppl < 1% vs **BF16** on 203,778 model-written assistant tokens in 11 domains. Card says "Serving engine: TensorFold" | 363.3 GiB | Her card says so. **No public engine recipe:** no Ergo repo in the MiaAI-Lab GitHub org (`gh repo list MiaAI-Lab`), and upstream CUDA has no Ergo forward. I also read her `config.json` quantization_config (mcg codebook, up 2 / down 3 bpw, "routed_experts_only"); nothing else of hers |
| HawkBearPig/Ergo-EXL3-3.08bpw (b17ff20d, 12-07), -3.25bpw (7bdc9caf, 12-03) | EXL3 mul1; experts 2-4 bits by layer, attention/shared/head 6; 720x2048 calibration (card) | 405.2 / 427.1 GiB | Yes, with **dgpp** (below); card: "exllamav3 has no Ergo architecture" |
| HawkBearPig/dgpp (GitHub, Apache-2.0, HEAD b3a0f997, 2026-12-10) | C++/CUDA engine for GB10, TP over RoCE on 1/2/4 Sparks, reads EXL3/NVFP4/MXFP4 etc. in place, DSpark/MTP/DFlash2, logprobs. README table: Ergo EXL3 3.08 bpw, 4 nodes: 32-53 tok/s C1 decode, 60-88 at C8, cold prefill 3.06 / 11.3 / 45.6 s at 2K / 8K / 32K; context 491K (3.08) / 159K (3.25); DSpark adaptive 0-7 | engine | **Yes** (their claim) |
| TensorFold/Ergo-TFQ-3.00 (94316239, 12-05) | TFQ trellis 3.0 bpw for mlx_tf/vulkan_tf | 426.4 GiB | No CUDA forward; 106.6 GiB/rank before overhead |
| heliophage/Ergo-REAP192-TFQ5-1.80bpw-TensorFold (26e1c813) | expert-pruned (192 of 256) TFQ5 | 194.0 GiB | A different (pruned) model; no CUDA forward |
| ggml-org/Ergo-GGUF (ca71aedd) | GGUF, llama.cpp | 579.3 GiB | llama.cpp has Ergo (#33485, merged 12-02; `src/models/ergo.cpp`); RPC layer split only |
| Firworks/Ergo-IQ2_S-GGUF (44f0055c), antirez/ergo-gguf (6d4d3445) | 2-bit GGUF (antirez: IQ2_XXS up / Q2_K down, for his DwarfStar engine, "tested on ... DGX Spark" with SSD streaming) | 337.2 / 342.8 GiB | llama.cpp RPC / DwarfStar; slow |
| nota-ai/Amazon-Ergo-NVFP4, willyb23/Ergo-NVFP4 | NVFP4 | 614.5 GiB | No (too big) |
| kindlingai/amazon-ergo-exlr8-k2-k3-k4 (3eaf127a) | EXLR8, Mac | 1175 GiB | No CUDA backend |

## 3. Our own assets

- **ExLlamaV3 `ergo` arch:** `~/research/ergo-sparks/exllamav3`, branch `ergo`, from upstream 0b2aa9e.
  - Ergo commits: 5ca9be1 (arch, residual gates, per-expert norm, transposes), a6f6fa9 (file-only transposes,
    Cholesky dump switch), ae2f737 (routed up scaled by 1/4, `expert_interm_div`, no routed-scaling compensation
    under the per-expert norm).
  - Two later commits on the branch are Ornith tooling, not Ergo: 291b1a5, 1881e5b (2026-12-09).
  - 370 lines over 9 files (`git diff --stat 0b2aa9e..ergo`).
  - Upstream ExLlamaV3 (turboderp-org master 896a4f12, 2026-12-09, v1.7.2) still has **no** Ergo arch (its
    `architecture/` listing).
  - Port gate: isolated per-layer worst 6.0e-3 vs the reference (`results/step2-exl3-src-vs-ref.txt`).
- **Pack facts** (library copy, safetensors headers read today):
  - 327.53 GiB total: routed experts 315.74, embedding 4.00 (fp16), attention 2.82, shared expert 2.47, head 1.50,
    norms/routers/scales 0.74, layer-0 dense MLP 0.16.
  - Tensor names follow Amazon's layout: `layers.N.feed_forward.experts.E.{up_proj,down_proj}.{trellis,suh,svh,mul1}`,
    q/k/v split, `post_attention_residual.scale`, `expert_output_norm.scale`, `router_bias`, `gate_kernel.weight`.
  - Experts are stored one tensor per expert. Upstream's grouped kernel reads trellis tensors in place through a
    pointer table, so no repack is needed.
  - **Engine trap:** routed up weights carry a 1/4 scale (ae2f737). An engine must not compensate for it; the
    per-expert RMSNorm absorbs it.
- **Reference and gold data:**
  - `reference/ergo_ref.py` is a layer-streaming MXFP8 reference that runs any layer prefix and matches
    transformers on layers 0-7 (worst rel L2 4.9e-3; `results/step1-xcheck-l0-7.txt`).
  - Gold data on spark-dell2 `~/ergo/runs/`: `ref-heldout.pt` (13 GB: 64-layer hidden states and FP32 logits,
    8 passages x 513 tokens, `tools/kl-gate-dell2.sh`) and `ref-full.pt` (1.8 GB).
  - Activation maxima: `results/stats-full.json`.
  - KL gate (`logs/kl-gate.log` line 598, vs the MXFP8 source): KL mean 0.0586 (median 0.029, p99 0.379), top-1
    88.1%, ppl 6.287 -> 6.420. Isolated worst layer 6.6% (layer 10).
  - An 8-layer cut-down needs a new ergo_ref run with `--layers 8` for its own logits (estimate ~15 min on a Spark).
  - The isolated per-layer states for layers 0-7 are already in `ref-heldout.pt`.
- **Not like for like with Mia's numbers.** Her KL is vs BF16, on model-written assistant tokens, with only the
  experts quantized. Ours is vs MXFP8, on 8 prose/code passages, with everything at 2.5 bpw except the 6-bit head.
  Score both packs on one gate before drawing a conclusion.
- **Earlier TP4 TensorFold work:**
  - `ricursive`: `~/research/ripplespark-4dgx`, upstream v1.2.3 @6ec5fa4c + 15 patches
    (`patches-zig/0001-0015`). Dense EXL3 packs, SWA (1024) + full attention, TP=4 over one CX-7 port each to a
    RoCE switch (0010), `RANK_HCAS` for per-node HCA names, prompt-row partials at 3+ ranks (0011-0013), shared
    decode rounds and the DFlash2 drafter split over ranks (0006-0007, 0014-0015). This is our closest template
    for SWA attention + EXL3 dense + TP4 on this switch. Upstream ricursive stopped at TP2.
  - EXL3 relu2 routed experts: our fork's `lsb/r4-exl3` (9a7c1f0f + f50ba91d, 2026-12-09). Nemotron family,
    ExLlamaV3's fused MoE kernels, gateless relu2 like Ergo, single rank. It is on the stale e7c523e base. Use it
    as a known-good kernel/epilogue reference, not as a base.
  - GLM / DeepSeek V4.1 EXL3 MoE on 4 Sparks: Mia's DSv4.1 4x recipe runs on fabsw1 today (site notes: spark-max
    `~/dsv41-4x` @8ffa67d, NFS export of the HF cache to the Dells). Upstream GLM native is the general multi-rank
    path with EXL3 routed experts.

## 4. Memory fit on the 4 Dells (TensorFold, the playbook's method)

**Measured today** (ssh, read-only; no containers and no GPU processes on any of the four):

| Node | MemTotal | MemAvailable | Root disk free | Has the model |
|---|---|---|---|---|
| spark-max | 121.62 GiB | 116.23 GiB | 61 GB | no |
| spark-dell1 | 121.62 GiB | 116.48 GiB | 848 GB | no |
| spark-dell2 | 121.62 GiB | 116.35 GiB | 64 GB | yes: `~/ergo/out/ergo-2.5bpw` (328 GiB). Also on disk: `~/ergo/work` 377 GiB (conversion work and checkpoint backup) and the 1.09 TiB MXFP8 snapshot in the HF cache, which is also in the library |
| spark-dell3 | 121.62 GiB | 115.91 GiB | 725 GB | no |

The library copy is at `/srv/models/Amazon/zrresearch-Ergo-exl3-2.5bpw` on manager (INDEX row verified).

**reserve** = max(4, 121.62 / 10) = **12.16 GiB**, the engine default (section 1). Mia-style 6-9 GiB is a choice
that needs the operator's go.

**loaded_weights per rank (estimate).** Assumptions:
- Routed experts, attention, shared expert and the dense MLP shard evenly over 4 ranks (by expert or by slicing the
  4096-wide intermediate into 1024 = 8 Hadamard blocks; either way a quarter).
- Embedding, head and small tensors replicated (worst case).
- Load overhead +7% (playbook default; no Ergo build of ours has loaded yet, so this is not measured).

| Part | Files, whole model | Per rank |
|---|---|---|
| Routed experts | 315.74 GiB | 78.94 GiB |
| Attention + shared + layer-0 dense | 5.45 GiB | 1.36 GiB |
| Embedding (replicated) | 4.00 GiB | 4.00 GiB |
| Head (replicated; 0.38 if vocab-sharded) | 1.50 GiB | 1.50 GiB |
| Norms, routers, scales (replicated) | 0.74 GiB | 0.74 GiB |
| **Files per rank** | | **86.5 GiB** |
| **Loaded, files + 7% (estimate)** | | **~92.6 GiB** |

**KV per stream, per rank.** Ergo has 16 global layers and 48 sliding layers (window 512), 8 KV heads, head_dim
128. TP4 puts 2 KV heads on each rank, so 1 KiB per token per layer per rank in BF16. Global layers: 16 KiB per
token per rank. Sliding layers: about 24 MiB per stream (48 x 512 x 1 KiB), plus prefill-chunk room.

| Window | BF16 KV | FP8 KV |
|---|---|---|
| 64K | 1.0 GiB | 0.5 GiB |
| 128K | 2.0 GiB | 1.0 GiB |
| 256K | 4.0 GiB | 2.0 GiB |
| 1M | 16.0 GiB | 8.0 GiB |

These figures leave out the engine's per-stream scratch. The engine's startup line gives the real stream_bytes.

**DSpark** (BF16, 6.0 GiB of weights):
- Sharded over 4 ranks: ~1.5 GiB per rank.
- Replicated: 6.0 GiB per rank.
- Its KV: 5 layers x 32,768-token window x 4 KiB = 640 MiB per stream, or 160 MiB per rank if sharded.

**Room and streams** (estimate; worst node spark-dell3, MemAvailable 115.9):

| Setup | Room | Streams at 256K, BF16 KV | Streams at 256K, FP8 KV | Streams at 128K, BF16 KV |
|---|---|---|---|---|
| No drafter | 115.9 - 92.6 - 12.2 = **11.1 GiB** | 2 | 5 | 5 |
| DSpark sharded (+0.16 GiB KV per stream) | ~9.6 GiB | 2 | 4 | 4 |
| DSpark replicated (+0.64 GiB KV per stream) | ~5.1 GiB | 1 | 1 | 1 |

The prompt cache gets what the streams leave.

**Other packs, same method (rough, all shared evenly):**
- Mia's: 363.2 / 4 = 90.8 GiB files, ~97 GiB loaded, ~6.6 GiB room: 1 stream at 256K BF16.
- HawkBearPig 3.08: 101.3 GiB files, ~108 GiB loaded. That does not fit under TensorFold's default reserve; dgpp
  uses its own memory plan.

**Check before any decision** (playbook Phase 2 step 5): a real load of the full model at TP4, reading the startup
line (`model X GiB; N streams ... of Y GiB left after a Z GiB reserve`).

**Disk plan:**
- Each rank needs about a quarter of the files. A full local copy does not fit on spark-max or spark-dell2.
- Option A: export spark-dell2's copy read-only over the fabric NFS, as the DSv4.1 4x recipe does from spark-max.
- Option B: copy the pack to spark-dell1 and spark-dell3 (both have room) and put the head on one of them.
- Freeing space on spark-dell2 or spark-max (e.g. `~/ergo/work`, 377 GiB) is the operator's call. Nothing was deleted.

## 5. Options, ranked by expected effort

Hours are agent working hours, my estimate. Our record says estimates slip both ways: the Ergo convert took 4.5
days against a 2.5-day plan, and the R4-B EXL3 port was estimated at 5-6 days and done in about 1.

| # | Option | Hours | Gates it needs | Risks |
|---|---|---|---|---|
| a | **Upstream TensorFold as is** | 0 if a CUDA Ergo forward lands upstream; it has not (section 1) | All of section 6 | Waiting is not a plan. Upstream's CUDA Ergo expert path is TFQ5, not EXL3, so even its forward would not load our pack without an EXL3 loader. Check upstream before each phase, so we don't redo what upstream adds |
| d1 | **dgpp + HawkBearPig/Ergo-EXL3-3.08bpw as a measured baseline** | 6-10 h: download 405 GiB to the library (several hours, unattended), stage, start, speed suite, NLL gate through its logprobs | Our speed suite and `exact`/`reuse`/`needle` through its API; fidelity on the same text as ours (it serves logprobs) | Third-party engine, not TensorFold. It must still run from a SparkMan launcher. Disk on spark-max/dell2. Loading **our** pack in dgpp is unknown: its Ergo loader is described only for HawkBearPig's layout (one file per layer); I did not read beyond its README. Not our build: a baseline and comparator, not the deliverable |
| b | **Port into TensorFold, on upstream HEAD** (recommended) | 45-80 h without a drafter (see the plan); DSpark +15-25 h | Kernel contracts on device; isolated and chained vs the reference (and vs ExLlamaV3's forward on the same pack, to separate port error from quantization); deterministic twice; TP4 = TP1 token IDs on the 8-layer model; KL gate repeat (~0.0586); API gates; speed suite at 1/2/4 streams | (1) EXL3 relu2 expert mode does not exist upstream: a new act mode in `exl3_experts` (up-only + relu2 epilogue) or reuse of our lsb/r4-exl3 kernels. (2) TP4 placement: GLM native's path is general but GLM-specific; our ricursive 0010 is v1.2.3-era. (3) Tokenizer and chat/tool format: upstream fixed Ergo tokenizer quirks only in mlx_tf (#7005); the main server needs the same, plus Ergo's reasoning and tool-call format. (4) Rebase churn: upstream moves ~100 commits a day. (5) Fit is tight (~11 GiB room); FP8 KV or a lower reserve may be needed for 256K x 4 |
| c | **vLLM / SGLang** | Not feasible on 4 Sparks as released. An EXL3 quant method + relu2 MoE kernel inside vLLM's Ergo model: 60-100+ h | Same as (b), plus vLLM's own multi-node path on sm_121 | Official formats need ≥ 583 GiB (146 GiB/rank). vLLM Ergo is on main/nightly only (not v0.35.0); SGLang Ergo is unmerged. MXFP4 on 8 Sparks would fit (~73 GiB/rank) but fabsw1 and fabsw2 are not linked (site notes, operator 2026-12-07) |
| d2 | llama.cpp RPC with a 2-bit GGUF (Firworks IQ2_S 337 GiB / antirez 343 GiB) | 6-10 h | Speed suite; NLL through llama-server logprobs | Layer split over RPC (no TP): slow decode. Different quantization, so a different model to evaluate. Useful only as a quality cross-check |
| d3 | Use Mia's pack in our port instead of ours | +2-4 h on top of (b) (download 363 GiB, loader names/codebook mcg) | Same KL gate on both packs first | Room ~6.6 GiB (1 stream at 256K BF16). Its tensor layout is unknown (I did not open her index). It is her build: framing per `framing-not-copying-mia`. Worth it only if the shared gate shows a large fidelity gap that our own re-quant cannot close cheaply |
| d4 | Re-quantize our pack with attention/shared/dense at 6 bpw (Mia-style split, our own bits) | ~2-4 h of work + a single-node convert of the non-expert parts only (hours, not days; the experts can be reused if the converter allows; check) | KL gate | Adds ~7.6 GiB in total (~1.9 GiB/rank). Decide only after measuring which component dominates our KL (fake-quant swap per component in the ExLlamaV3 sim) |

## 6. Recommended plan (checklist)

Every GPU step below needs the operator's go. Long runs go through `pnpm -s job run` with a watchdog. Serving goes
through SparkMan launchers.

**Phase 0 (baseline, before porting)**
- [ ] 0.1 Pin upstream TensorFold `origin/main` 609a9e93 (2026-12-11 04:36 UTC) as the base. Re-fetch and re-check
      for a CUDA Ergo forward at every phase start.
- [ ] 0.2 Fidelity gate on every candidate pack, with one gate and one text set, run twice for identical numbers:
      ours, Mia's (if fetched), HawkBearPig 3.08. Add model-written assistant tokens (our evals' answers) to the
      8 held-out passages, so ours can be compared with her card's set. Reference: MXFP8 (have it). Optional:
      Bedrock (needs AWS creds) or BF16 via our ref.
- [ ] 0.3 d1: dgpp + HawkBearPig 3.08 on the 4 Dells as the speed and quality baseline (speed suite 1/2/4 streams,
      prose/code/count, T=0 and 0.7, prefill 2K/8K/32K; `exact`/`reuse`/`needle`). Also try whether dgpp loads our
      pack.
- [ ] 0.4 Disk: choose the NFS export from spark-dell2 or a copy to spark-dell1/spark-dell3. Raise freeing `~/ergo/work`
      with the operator.

**Port (single rank first; option b)**
- [ ] 1.1 Ergo forward on CUDA from upstream's Ergo kernels (residual/norm, qk-norm RoPE/NoPE, router, relu2,
      per-expert norm + weighted sum), plus SWA-512 + global attention with a paged KV (the ricursive SWA pattern).
- [ ] 1.2 EXL3 loader for our tensor names; EXL3 dense linears (upstream); routed experts with an up-only relu2
      mode in `exl3_experts` (per-slot outputs into `ergo_expert_rmsnorm_weighted_sum`); no compensation for the
      1/4 up scale. Mind FP16 overflow at layer 5 (handled by the fold; keep FP32 accumulation).
- [ ] 1.3 Tokenizer (port the mlx_tf #7005 fixes), chat template, reasoning and tool-call format.
- [ ] 1.4 Gates on the full model streamed by layer, or on layers 0-7: isolated per layer vs `ref-heldout.pt` and vs
      ExLlamaV3's forward of the same pack (port error ≤ ~1e-2 relL2 vs ExLlamaV3; quantization error separate).
      Run twice, identical.

**Cut-down 8-layer model**
- [ ] 2.1 Build `ergo-2.5bpw-l0-7`: layers 0-7 + embedding/head/norm from our pack (~41 GiB, estimate) and its
      config. Gold logits: `ergo_ref.py --layers 8 --all-logits` on the held-out ids.
- [ ] 2.2 TP1 on one Dell: logits vs gold (KL), greedy shas, deterministic twice.
- [ ] 2.3 TP2, then TP4 on the 4 Dells (GLM-native-style placement, or port our ricursive 0010 rank/RoCE pieces):
      token IDs equal to TP1 (E1 at least, relL2 stated). Run twice.

**Full TP4**
- [ ] 3.1 Full load at TP4. Read the startup line, record loaded GiB and streams at 128K/256K, replace the
      estimates in section 4, and decide on the window, KV format and reserve with the operator.
- [ ] 3.2 KL gate through the engine (logit dump, since TensorFold rejects logprobs): expect ~0.0586 ± small vs
      the ExLlamaV3 figure.
- [ ] 3.3 API gates: `exact`, `reuse` ≥ 90%, `needle` at the served window.

**Speed suite**
- [ ] 4.1 Speed suite (template `api_gates.py bench`) vs the dgpp baseline, like for like.
- [ ] 4.2 Check that total throughput scales across 1/2/4 streams (the shared-streams lesson).
- [ ] 4.3 Profile (nsys) at 1 stream for the round budget.

**DSpark**
- [ ] 5.1 Drafter port from the upstream CUDA DSpark code (ERNIE/Inkling2/DSv4.1) and mlx_tf's Ergo-dspark as the
      exact reference. `exact` gate (drafts on/off/concurrent identical); acceptance on prose/code/count; memory
      re-fit.

**Tier 2**
- [ ] 6.1 Before a multi-day eval: slowest answer fits the timeout (max_tokens / per-stream tok/s); watchdog counts
      errored samples.
- [ ] 6.2 Tier 2 paired vs a baseline (Bedrock if creds, else dgpp/HawkBearPig) with the junk scan. Server
      defaults: temperature 1.0, top_p 0.99 (generation_config).
