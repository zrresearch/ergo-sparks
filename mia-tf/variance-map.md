# Ergo 1.1T on TensorFold (Mia recipe): where a row's greedy bits depend on the batch

Read-only code analysis, 2026-12-13. Tree: `tf-patched/` (TensorFold bf1a2eb2 + the recipe's 55 patches). Citations are
`path:line` relative to `tf-patched/` unless marked `recipe/`. Nothing was built or run.

Served defaults assumed (recipe `scripts/config.sh`, `start.sh` `common_env`): TP=4, `--parallel 4`, context 524288,
`TF_ERGO_KV5=1` (Q5 Hadamard KV), `TF_ERGO_DENSE_Q8=1`, DSpark drafter loaded, `TF_COMM_BACKEND=roce`,
`TF_TP_ROCE_FAST=1`, `TF_TP_MAILBOX_MAX_KB=1024`, `TENSORFOLD_PREFILL_SHARE=0.68`. The model is 2.5 bpw mul1, so the EXL3
expert path runs the K2=5 kernels; MoE is TP4 with hidden stripes (`TF_ERGO_MOE_TP4` and `TF_ERGO_TP4_HSTRIPE`
default on, `zig/src/families/ergo/load.zig:155-170,428`). The "single KB" threshold is `TF_TP_ROCE_SINGLE_KB`
(unset in the recipe, so the engine default of 32 KiB applies).

## 0. Summary

1. **This build has no prompt cache for Ergo.** The family declares `prompt_cache_gib = 0` and no `snap_save`/`snap_restore`
   hooks (`zig/src/families/ergo/native.zig:21-24`), so the native host never creates a prompt store
   (`zig/src/native/cuda.zig:399`, `zig/src/native/cuda_kv_pool.zig:232`: `copied = 0` without `snap_save`). Every request
   takes a fresh slot with `s.cached = 0` (`native.zig:935`) and prefills from position 0. The prompt is cut on a fixed
   4096-row grid (`native.zig:948-969`, `MAX_ROWS = 4096` at `forward.zig:22`). The host's scheduler cap never applies,
   because the Ergo backend does not set `chunk_invariant` (`zig/src/core/lane_host_fill.zig:304-312`,
   `zig/src/core/lanes/backend.zig:99`). So a given prompt always runs the same passes, whether it is cold, "warm",
   alone or beside others. Prompt passes never mix requests: `promptChunk` is one slot (`engine.zig:345`). **The
   measured serial-repeat failures (6/10) therefore come from decode, not from a cache.**
2. **Decode/verify is where bits move.** One decode step holds 1..36 rows (`MAX_DECODE_ROWS = 36`, `forward.zig:24`).
   Nearly every op picks its kernel, split count or precision by (a) the step's total rows, (b) the most rows any one slot
   has in the step, (c) how many slots share the step, or (d) the longest context in the step. A row's bits change
   when a neighbor joins, when drafts are on (K+1 verify rows), when K changes, and when a tree is used. Serial repeats
   with drafts on differ because the draft/verify shapes come from learned scheduler state (adaptive K, EMAs,
   calibration, cost tables) that changes from run to run.
3. **What is already invariant (by code):** the decode TP sums (RoCE rank-order FP32 sums in both direct and RS modes),
   the embedding sum, split-K reductions (last CTA sums the partials in fixed index order), argmax tie-breaking, Q5 KV
   writes, the RoPE table, and EXL3 input rotation.
4. **No env-only path to exact decode exists.** The Inkling fix (2 switches) has no Ergo equivalent. You need about five
   small patches behind one flag, plus `TF_ERGO_TREE=0` and `TF_ERGO_Q8_FAST_DEC=0` (section 1.9).

## 1. Batch-dependent paths in a decode/verify step (ranked by likely impact)

How a step is formed: `Engine.forwardGreedy` (`engine.zig:130`) → `Model.decode` (`forward.zig:8082-8159`) → `launchBody`
with `prefill_slot = null` (`forward.zig:2280`). `decode` derives three step-level values: `ab = attnBucketOf(max_end)`
(0 when every row's position is ≤ 4096, else 1; `forward.zig:37-39`), `attn_kind` from the most rows any one slot has
in the step (`forward.zig:8118`: 2 = every slot has 1 row, 1 = ≤ 10 rows, 0 = more), and `grp_tag` from the number of
slot groups (`forward.zig:8121-8125`). It also picks the CUDA graph by `(rows, ab|mode, head_mode)` (`forward.zig:8129`).
A verify step is built in `verifyFn` (`native.zig:1110-1176`): rows from every stream's window are concatenated, and
if all streams are greedy it calls `forwardGreedy`, otherwise `forwardSample`.

### 1.1 Attention kernel family switches per step (largest source: drafts on vs off, and any neighbor that drafts)

| What | Where | Mechanism |
|---|---|---|
| Kernel choice | `forward.zig:6624-6690` | `attn_kind` is a whole-step value: if **any** slot has ≥ 2 rows, **every** row (including a drafts-off neighbor's single row) goes to `ergo_attn_verify_q5_tc_b10` (≤ 10 rows per slot) or `ergo_attn_verify_q5_tc` (NW=8, > 10 rows; trees can reach 16). Otherwise `ergo_attn_decode_q5_tc_qf16`. |
| Precision | decode: `attention.cu:319-470` (Q and K as FP16 into an FP16 MMA); verify: `attention.cu:1472-1600` (Q quantized to **FP8 e4m3** with a per-head scale, K unpacked to e4m3: `q5_unpack_32_to_e4m3_smem_swz`, `attention.cu:1428`) | Verify rows compute QK^T in FP8, while plain decode uses FP16. They cannot match bit for bit. |
| Q prep | `forward.zig:6493-6494, 6591`; `glue.cu:490-627` | `Q_MODE` 1 (FP8 Q, verify b10) vs 2 (FP16 Q, decode) vs 0. The K/V writes are the same in all three modes. |
| Key partition | decode: `attention.cu:362-367` (each row's own span, split into `n_chunks` tile ranges); verify: `attention.cu:1513-1525` (the **group's** span `[min_rp+1-window, max_pos+1)` split into `n_chunks`) | A verify row's chunk boundaries depend on the other rows in its group: K, tree shape, and the window start of the lowest row. |
| Partial precision | `forward.zig:6623, 6652, 6693` | Global layers with `ab = 1`, ≥ 2 rows and kind 1 store split-K partials as **BF16** (`*_bf16po`, `ergo_attn_merge_bf16`); other cases use FP32. |
| Trees | `native.zig:1127-1160`; `forward.zig:8106-8107`; `attention.cu:1513-1520` | Tree rows carry `rope_pos ≠ pos` and a mask; the group span and the `is_tree` path change. Accepted rows' KV is then moved by `compactKv` (`engine.zig:371`, `attention.cu:1919-2046`). |

**Existing switches:** none selects one attention family for all rows. `TF_ERGO_Q5_QHOIST=0` only moves where Q is
quantized. `TF_ERGO_KV5=0` (FP8 KV) has the same decode/verify split. `TF_ERGO_TREE=0` (default 1, `native.zig:2122`)
removes tree rows and KV relocation.

**Smallest change (patch P4a):** under an exact flag, force `attn_kind = 2` for every decode/verify row
(`forward.zig:8118`). The decode kernel then handles each row on its own causal span (`pos_buf[r]`), which is correct
for linear verify windows because every row's K/V is written by `qk_rope_kv` before attention runs (`forward.zig:6580-6592`).
This requires `TF_ERGO_TREE=0`: the decode kernel has no tree mask. **Cost:** a verify step reads K/V once per row
instead of once per slot group. That costs nothing at short context and up to about (K+1)× the attention bytes on the 16
global layers at long context (estimate; for example 9 rows at 100K tokens is several GB per step). A cheaper later
option is a grouped verify kernel with FP16 QK and chunk boundaries at absolute positions, so that rows share K/V loads
but each row folds the same fixed key chunks as decode.

### 1.2 Attention split count (`n_chunks`) depends on the batch

| Layer | Where | Values |
|---|---|---|
| Global | `forward.zig:2403-2408` | `ab = 0`: 16. `ab = 1`: 64 for one slot group (48 with `TF_ERGO_ATTN_C1_NCH64=0`), 36 for 2, 24 for 3, 18 for ≥ 4. `ab` is set by the **longest position among all rows in the step** (`forward.zig:8092-8110`), so a 5K-token neighbor switches a 1K-token row from 16 to 64 or 36 chunks. |
| Local (sliding 512) | `forward.zig:6619-6620` | One group: 16 chunks. Several groups and `ab = 0`: 8 chunks (< 8 rows) or 6 (≥ 8 rows). Several groups and `ab = 1`: 12 / 8 / 6 by group count. |

The decode kernel splits a row's tiles proportionally (`t_lo = total_tiles*ch/n_chunks`, `attention.cu:364-365`), so
the chunk count alone changes the fold. The merge is order-fixed for a given count (`attention.cu:2120-2190`).
**Existing switch:** only `TF_ERGO_ATTN_C1_NCH64` (64 vs 48 at C=1).

**Smallest change (patch P4b):** under the exact flag, use constants (local 16, global 64) for every decode/verify row,
regardless of `ab`, `grp_tag` and `rows`. **Cost:** global layers at ≤ 4K context launch 64 instead of 16 chunk CTAs,
mostly empty, and merge over 64 partials. Expect about 0.1-0.3 ms per step (estimate). Long-context speed is unchanged
for one stream and slightly lower for C=2..4 (fewer waves balanced).

### 1.3 EXL3 mul1 expert kernels: four up and four down families by row count

With the K2=5 model and default switches (`forward.zig:7205-7520`):

| Rows in step | up_proj | down_proj (hidden stripe) |
|---|---|---|
| 1 | `ergo_exl3_r1_up_k5_w4_s4_sk3` (split-K 3; `exl3_experts.cu:5054`, `forward.zig:7225`) | `ergo_exl3_r1_dn_k5_hs_wk4wn2_s4_sk1` (`exl3_experts.cu:4746`, `forward.zig:7266`) |
| 2 | `ergo_exl3_grp_up_k5_wk4wn2_s4` (`forward.zig:7425-7428`) | `ergo_exl3_grp_dn_k5_hs_w8_s4` (`use_k5_dn_w8`, `forward.zig:7448, 7487`) |
| 3-5 | `ergo_exl3_grouped_up_k5_w4_s4_sk3` (`use_up_k6_sk`, `forward.zig:7373`) | `grp_dn_k5_hs_w8_s4` |
| 6-16 | `ergo_exl3_hsk_up_k5` (deterministic stream-K over 192 CTAs; the K split per row depends on total work; `forward.zig:7371`, `exl3_experts.cu:7028-7050`) | `ergo_exl3_hsk_dn_k5_hs` (`forward.zig:7447`, `exl3_experts.cu:7381`) |
| 17-36 | `ergo_exl3_grouped_up_k5_plan_fused` (16-member plan tiles; `forward.zig:7121, 7302-7330`) | `ergo_exl3_grp_dn_k5_hs_plan16` (`forward.zig:7347`) |

Each family has its own split-K count and warp-K layout, so a row's expert sums change with the step's rows. Every
split-K reduce is deterministic: the last CTA adds the partials in index order (`exl3_experts.cu:4994-5016,
3382-3400`). Run to run is fine; row count to row count is not. Prompt passes of < 128 rows use this same ladder
(`fast_prompt`, `forward.zig:6700`).

**Existing switches** only reshape the ladder: `TF_ERGO_K5_HSK` (default 1; 0 removes the stream-K kernels),
`TF_ERGO_UP_K6_SK` / `TF_ERGO_UP_K6_SK_MAX` (1 / 6), `TF_ERGO_K5_R1_OPT` (1), `TF_ERGO_DEC_PLAN32` (0; plan32 tiles from
17 rows), `TF_ERGO_TP4_EXL3_OPT` and `TF_ERGO_DN_K6_WK4_MIN` (non-stripe down only). None of them gives one family.

**Smallest change (patch P3):** under the exact flag, take the plan path for every decode row count
(`use_plan_dec = fast_spec and (rows >= 17 or exact)` at `forward.zig:7121`, with `use_plan_dec_pre` and
`fused_plan16_group` at `forward.zig:6853-6857`). The plan16 kernels are MMA tiles with a fixed warp-K split, so a row's
sum should not depend on its tile mates. The harness must confirm that. **Cost:** this is the biggest one. At 1-16 rows
the specialized split-K and stream-K kernels exist to fill 48 SMs. Plan16 at 1 row launches about 64 CTAs per projection,
which may cost 20-40% on expert time at C=1 (estimate; measure). The cheaper alternative is to give plan16 a fixed
split-K chosen by shape only, so small steps keep their parallelism.

### 1.4 Dense Q8 GEMV/GEMM: four kernel families by row count (wqkv, wo, layer-0 dense FFN, shared expert, LM head)

`runDenseActEx`, `forward.zig:1200-1519`. Each family has a fixed per-row summation order inside itself:
- **gemv_stream** (`glue.cu:2817-2930`): `ergo_q8_gemv1/2/4/8/9` share one order. Lane-strided FMA, then a warp xor-reduce.
- **gv** (`glue.cu:3461-3550`): the W4 kernels (m1..m8) share one order, and the W8 kernels (m4..m8) share another. W4 ≠ W8.
- **tc direct** (`glue.cu:2966-3290`, all `WK=4`): `ergo_q8_tc_*` and `ergo_q8_tc_nt2_*` at BM 4..48 share one K loop and
  a fixed `red[0..3]` fold. With per-row-independent MMA, rows are invariant across BM and NT. This is the best candidate
  for a single family.
- **c128** (`glue.cu:3730-3858`): yet another layout.
- **tc packed** (`glue.cu:3317-3445`, `WK=4`): LM head only, every row count ≤ 36 (`forward.zig:1309-1334`). Probably
  invariant across BM; check it in the harness.

The ladder at the default switches (`TF_ERGO_Q8_FAST_DEC=1`, `TF_ERGO_Q8_TC_SMALL=1`, `TF_ERGO_Q8_C128_MASK=0x3A`):

| Projection | 1 row | 2-3 | 4-8 | 9 | 10-16 | 17-32 | 33-36 |
|---|---|---|---|---|---|---|---|
| wqkv (k=8192, n=2560) | gv W4 | gv W4 | gv W8 | tc | tc (mask bit 4 off) | c128 | tc |
| wo (k=2048, n=8192) | gv W4 | gv W4 | gv W4 | tc | c128 | c128 | tc |
| L0 dense up (ReLU²) | gv W4 | gv W4 | gv W8 | tc | tc | tc | tc |
| shared up/down (overlapped, so `allow_fast_q8=false`, `forward.zig:6812-6815`) | **gemv1** | tc | tc | tc | tc | tc | tc |
| LM head (packed) | packed | packed | packed | packed | packed | packed | packed |

Lines: fast path `forward.zig:1359-1438`, `q8_tc_small` 1440-1451, rows 5-8 1453-1464, ≥ 9 1466-1496, gemv
1498-1519, packed 1309-1334, deq + cuBLASLt (> 192 rows, prompt only) 1336-1348.

**Existing switches:** `TF_ERGO_Q8_FAST_DEC=0` removes the gv and c128 paths. Every row count ≥ 2 then lands in the tc
family; only **1 row** stays on `gemv1`. `TF_ERGO_Q8_TC_SMALL=0` moves 2-4 rows to gemv (worse). `TF_ERGO_LMHEAD_PACK_Q8`
must stay 1: with 0, a 1-row LM head falls to `gemv1_f32`.

**Smallest change (patch P1):** set `TF_ERGO_Q8_FAST_DEC=0`, and under the exact flag send `rows == 1` to
`ergo_q8_tc_nt2_m4_*` (relu2 variant included) instead of `gemv1` (`forward.zig:1498-1501`). **Cost:** the R26 notes
credit the gv path with several ms per step at 2-4 rows. Expect about 5-15% slower dense projections at C=1-2, and a
few % of step time (estimate).

### 1.5 Router: logits kernel and selection kernel by row count

- Logits: ≤ 9 rows use `ergo_router_bf16_gemv1/4/9` (`forward.zig:6840-6849`). These share one per-row order
  (`glue.cu:1324-1396`) but launch with `grid.y = 1`, so they only cover ≤ 9 rows. ≥ 10 rows use **cuBLASLt** F32 GEMM
  planned per `(rows, n, k)` (`forward.zig:6851`, `Gemms.run` at 98-108). This is the direct analog of Inkling's
  cuBLASLt-by-row-count issue.
- Selection: `ergo_sigmoid_topk_router_group_r1` (1 row), `..._group_256` (2-16), `..._plan16_256` (17-40), or the
  generic one (`forward.zig:6853-6921`; kernels `glue.cu:1399-2180`). They are probably the same math, but that is unverified.

**Smallest change (patch P2):** under the exact flag, launch `router_bf16_gemv9` with `grid.y = ceil(rows/9)` for every
decode row count, and use a single selection kernel (`plan16_256` when P3 is on). **Cost:** negligible (256 × 8192 router).

### 1.6 Tree verification

This is on by default (`TF_ERGO_TREE=1`, `native.zig:2122`, `lazy_tree = true` at 273). Tree rows sit at physical
positions `base + index` with logical `rope_pos`. They change the verify attention span (1.1), and accepted KV is moved
afterwards (`recordPathRelocs`/`compactKv`, `native.zig:985-1023`, `attention.cu:1919-2046`). Even with invariant
kernels, a tree row's key layout differs from the linear decode of the same path. **Set `TF_ERGO_TREE=0`** for exact
serving. The cost is the tree's accepted-length gain; I found no number in the code.

### 1.7 Greedy rows in a mixed greedy/sampled batch

Only matters if greedy and sampled requests share a step. `all_greedy` is a per-step value (`native.zig:1121-1123,
1171-1175`). If any stream samples, greedy rows go through `forwardSample` with a `top_k = 1` rule
(`native.zig:1155-1162`) on **BF16** logits (`dist_sample`, `forward.zig:7993-8000`). Pure-greedy steps use the F32
argmax (`forward.zig:7871-7893`, `glue.cu:5387-5463`, lowest-index ties). Rounding to BF16 can change the winner at
near-ties. **Patch P5 (optional):** in mixed steps, take greedy rows' tokens from the F32 local argmax, which can run
next to the sampler.

### 1.8 Paths that are invariant (checked in code) or only conditionally relevant

| Path | Where | Status |
|---|---|---|
| TP sums in decode (wo, MoE tail, embedding) | `roce_device.cuh:205-267` (`sum_multi_bf16`/`_f32`: `((r0+r1)+r2)+r3` in FP32, then one BF16 rounding), RS variant `roce_device.cuh:205-216, 697-716`, fused loaders `roce_device.cuh:677-695` | **Invariant.** Direct, 2-hop RS (≥ 320 KiB, `TF_TP_ROCE_RS`), single vs dual rail (`TF_TP_ROCE_SINGLE_KB`): all use rank order, by design ("bit-exact FP32 rank-order sum", `roce_multi.zig:666`). |
| Which collective decode uses | `forward.zig:1733, 1789, 1826` (fused if `rows ≤ 36` and bytes ≤ `roce_max_bytes`); `hybrid.zig:113-128` (larger messages go to NCCL) | **Conditional.** With `TF_TP_MAILBOX_MAX_KB=1024`, every decode reduce stays on RoCE rank-order sums. The engine default of 256 KiB would send > 16-row reduces to NCCL ring order, which depends on size. Keep 1024. Keep `TF_TP_ROCE_RELAY` off (it caps `fits`, `roce_multi.zig:656-659`) and `TF_TP_ROCE_RING_AR` off. `TF_TP_ROCE_FALLBACK=nccl` would make every reduce NCCL if RoCE fails at start. |
| MoE combine/norm tail | `forward.zig:6923-6925, 7665-7689`; `roce_multi.zig:1124-1205` | **Same kernel for 1-36 rows** (`TF_ERGO_TP4_FUSE_TAIL=1`, `TF_ERGO_TP4_FUSE_MAX_ROWS=36`). One CTA per row and rank-order sums. Lowering MAX_ROWS sends larger steps to the unfused epilogue (`forward.zig:7689-7735`). With hidden stripes, expert outputs need no cross-rank sum at all. `TF_ERGO_FUSE_MOE_ROCE*`, `TF_ERGO_TP4_PACK_SH_MAX_ROWS` and `TF_ERGO_DEC_SHARED_AR_ROWS` are inactive under the stripe layout (`forward.zig:6778-6783, 7630`). |
| Embedding | `forward.zig:2306-2368` | Each element sums one nonzero shard and zeros, so it is exact. The 2-way split above 32 rows does not matter. |
| Split-K reductions in EXL3 kernels | `exl3_experts.cu:1625, 2004, 3385, 4705, 4998, 5568` | Deterministic: last-arriving CTA, fixed index order. |
| Argmax | `glue.cu:5387-5463` | Deterministic, lowest index on ties. |
| EXL3 input rotation (`par4`/`par1`/`1r`) | `exl3_experts.cu:4209-4430`; `forward.zig:7157-7175` | Same per-element math in every variant. |
| Q5 KV quantization, RoPE | `glue.cu:490-627`; `forward.zig:2376-2385` (FP64 table from `rope_pos`) | Per row and per position. |
| CUDA graphs vs eager (`TF_ERGO_NO_GRAPH`) | `forward.zig:8126-8158` | Same launches; expected equal (confirm in the harness). |
| Float atomics | only in sampling (`sample_slices.cuh:594, 1285`) | Not on the greedy path. |
| Scheduler adaptivity (adaptive K, EMAs, calibration, measured cost tables, `TF_ERGO_VERIFY_SLOPE_EMA`) | `native.zig:426+, 1290-1310, 2097-2160`; `core/lanes/depth.zig` | No effect on bits **once 1.1-1.6 are fixed**. Today it is why serial repeats with drafts on see different verify shapes. |
| Slot index, row offset in step | per-row kernels; MMA rows are independent | Not a source once the families are fixed. |

### 1.9 Proposed exact mode (one flag, for example `TF_ERGO_EXACT=1`, read in `Model.init` next to `forward.zig:547-604`)

| Patch | Change | Est. cost |
|---|---|---|
| env | `TF_ERGO_TREE=0`, `TF_ERGO_Q8_FAST_DEC=0`. Keep `TF_TP_MAILBOX_MAX_KB=1024`, `TF_ERGO_LMHEAD_PACK_Q8=1`, `TF_ERGO_TP4_FUSE_MAX_ROWS=36`, `TF_ERGO_ROCE_SUM=1` | tree gain; dense 5-15% at small rows |
| P1 | 1 row → `tc_nt2_m4` (`forward.zig:1498`) | small |
| P2 | router gemv9 for every decode row count with `grid.y`; one selection kernel (`forward.zig:6840-6921`) | ~0 |
| P3 | plan16 expert path for every decode row count (`forward.zig:6853-6857, 7121`) | largest: maybe 20-40% expert time at C=1; better fix is split-K by shape in plan16 |
| P4a | `attn_kind = 2` for every decode/verify row (`forward.zig:8118`) | ~0 short context; verify attention ×(K+1) at long context |
| P4b | fixed `n_chunks`: local 16, global 64 (`forward.zig:2403-2408, 6619-6620`) | ~0.1-0.3 ms/step |
| P5 | F32 argmax for greedy rows in mixed steps (`engine.zig:178-200`) | ~0 |

`start.sh` forwards only listed variables (`recipe/start.sh:85-226`). A new flag name must be added to `common_env`,
or the image's defaults must change. `TF_ERGO_TREE` and `TF_ERGO_Q8_FAST_DEC` are already on the list.

## 2. Prompt passes and the "prompt cache"

- **Chunking today:** passes of `min(4096, remaining)` from position 0 (`native.zig:948-969`). `max_rows` from the host
  is always 0 for Ergo: `capRows` returns 0 when the backend is not `chunk_invariant` (`lane_host_fill.zig:304-306`).
  `TENSORFOLD_PREFILL_SHARE`/`_BUDGET` only delay steps. They never change the cut. One slot per pass
  (`engine.zig:345-364`, `forward.zig:8161-8222`).
- **Resume:** none. `snap_cut_invariant = true` (`native.zig:23`) feeds `requestStep` (`zig/src/native/cuda_snaps.zig:47-50`), but
  without `snap_save` no store exists, so nothing is kept or restored (`cuda.zig:399-421`). `copyPrefix` is used only in
  the start-up timing (`native.zig:452`).
- **So, for the stated goal, prompt passes are already reproducible:** the same prompt always gets the same passes,
  and the prompt kernels are deterministic run to run (fixed NCCL channels, `NCCL_MIN/MAX_NCHANNELS=4` in the recipe).
- **If a prompt cache is added later**, passes of different sizes use different kernels. Each of these would need the
  Inkling treatment:

| Pass rows (or position) | Kernel change | Where | Switch |
|---|---|---|---|
| < 128 | expert ladder from 1.3 (decode kernels) vs ≥ 128 tiled prompt kernels | `forward.zig:23, 6700` | none |
| ≥ 96 | W8A8: per-row int8 activations, then fused int8 GEMM or cuBLASLt int8 per row count (`runInt8`, `forward.zig:110-120`) for wqkv/wo/shared/dense | `forward.zig:1575-1592, 6496-6560, 6711, 6761-6770, 6805-6812` | `TF_ERGO_PREFILL_W8A8`, `_W8A8_FUSED`, `_W8A8_QKV`, `TF_ERGO_FUSED_S8` |
| > 192 (non-W8A8 dense) | dequantize + cuBLASLt BF16 GEMM planned per `(rows, n, k)` | `forward.zig:1336-1348`, `Gemms.run` 98-108 | none (falls back here only if W8A8 is off) |
| ≥ 10 | router logits on cuBLASLt | `forward.zig:6851, 3210, 3498, 5358` | none |
| ≥ 240 | micro-batch pipeline splits the pass into m0/m1 halves (`m0_raw` by rows) | `forward.zig:2411-2423` | `TF_ERGO_PREFILL_PIPELINE`, `TF_ERGO_M0`, `TF_ERGO_PREFILL_MB1_SPLIT` (640, `forward.zig:5180`), `_L0_PIPE`, `_L63_PIPE` |
| ≥ 240 / 480 / 1024 / 1536 / 2048 | dynamic exdn, hidden-stripe split, 2-phase, BM128 vs BM64 tiles, ping-pong | `forward.zig:2719-2723, 4762-4765, 5221, 5744, 5842-5849, 5952` | `TF_ERGO_PREFILL_DYN_EXDN`, `_K_DEFER`, `_2PHASE`, `TF_ERGO_TP4_PINGPONG`, `TF_ERGO_TP4_PP_MIN_ROWS`, `TF_ERGO_TP4_ROWQ_FFN`, `TF_ERGO_TP4_SPLIT_QKV` |
| any prompt pass | prompt FlashAttention with FP8 QK on Q5 KV, vs decode FP16 QK | `forward.zig:2409, 6598-6617`, `attention.cu:2194-3502, 3542+` | `TF_ERGO_KV5_FP8_QK` (prompt only, `forward.zig:605-611`), `TF_ERGO_PREFILL_FP8_QK`, `_FP8_PV` |
| sub-pass of 1024/2048 at position ≥ 8192 | split-K-3 prompt attention | `forward.zig:2972, 3090, 3325, 3882, 4000, 4232, 4880, 5121` | `TF_ERGO_PREFILL_ATTN_SPLITK` |
| ≥ 128 and wide | FP8 EXL3 prompt kernels | `forward.zig:4762, 6703` | `TF_ERGO_PREFILL_FP8_EXL3` |
| large reduces | NCCL ring (order by size) | `hybrid.zig:113-128` | `TF_ERGO_TP4_PREFILL_ROCE_RS` |

A resumed prompt would also mix rows computed by decode kernels (earlier replies) with rows from prompt kernels, as
Inkling did. The minimum for exact resume would be one kernel family for prompt and decode at every row count, which
is much more than section 1.

## 3. TF_ERGO_* / TF_TP_* switches on these paths

Defaults are engine defaults unless the recipe sets them. "Inkling analog" marks the four Inkling switches:
**PD** = `TF_INKLING2_PROMPT_DENSE` (cuBLASLt prompt GEMM planned per row count), **MP** = `TF_INKLING2_MIX_PRE`
(wide-mix plan by row count), **FS** = `TF_INKLING2_FA2_SLIDING` (sliding layers' prompt FA vs decode kernel),
**P4** = `TF_INKLING2_PROMPT4_FP8` (FP8-MMA prompt attention on global layers).

### Decode/verify (the ones that matter for the goal)

| Switch | Default | Effect on bits | Set for exact | Analog |
|---|---|---|---|---|
| `TF_ERGO_TREE` | 1 | tree verify rows, masks, KV relocation | **0** | - |
| `TF_ERGO_Q8_FAST_DEC` | 1 | gv/c128 dense kernels for ≤ 32 rows | **0** (plus P1) | PD (per-row-count dense) |
| `TF_ERGO_Q8_TC_SMALL` | 1 | 2-4 rows on tc (1) vs gemv (0) | keep 1 | PD |
| `TF_ERGO_Q8_C128_MASK` | 0x3A | which (rows, projection) use c128 | moot with FAST_DEC=0 | PD |
| `TF_ERGO_LMHEAD_PACK_Q8` | 1 | packed LM head, one family ≤ 36 rows | keep 1 | - |
| `TF_ERGO_DENSE_Q8` | 1 (recipe 1) | 0 = BF16 dense on cuBLASLt per row count | keep 1 | PD |
| `TF_ERGO_K5_HSK` | 1 | stream-K up/down at 6-16 rows | moot with P3 | MP |
| `TF_ERGO_UP_K6_SK` / `_MAX` | 1 / 6 | split-K-3 up at 3-6 rows | moot with P3 | MP |
| `TF_ERGO_K5_R1_OPT` | 1 | 1-row split-K kernels | moot with P3 | MP |
| `TF_ERGO_DEC_PLAN32` | 0 | plan32 vs plan16 tiles from 17 rows | keep 0 | MP |
| `TF_ERGO_DN_K6_WK4_MIN`, `TF_ERGO_TP4_EXL3_OPT` | 3, 1 | non-stripe down kernel choice | inactive (stripe on) | MP |
| `TF_ERGO_ROT_IN_PAR` | 1 | rotation kernel split | no bit effect | - |
| `TF_ERGO_ATTN_C1_NCH64` | 1 | global chunks 64 vs 48 at C=1, > 4K | moot with P4b | FS (split vs fold by call) |
| `TF_ERGO_Q5_QHOIST` | 1 | where Q is quantized (FP8 for verify, FP16 for decode) | moot with P4a | P4 (FP8 QK) |
| `TF_ERGO_KV5` | 1 (recipe 1) | Q5 vs FP8 KV; both have the decode/verify split | either | - |
| `TF_ERGO_DECODE_OVERLAP` | 1 | shared expert on aux stream; turns off fast Q8 for it | no change needed with P1 | - |
| `TF_ERGO_DECODE_DR_OVERLAP`, `TF_ERGO_DEFER_SH_DN` | 1, 2 | ordering only | - | - |
| `TF_ERGO_ROCE_SUM` | 1 | rank-order RoCE sums (vs gather + local sum) | keep 1 | - |
| `TF_ERGO_ROCE_FUSE` | 1 | fused sum+norm kernels (one per row) | keep 1 | - |
| `TF_ERGO_TP4_FUSE_TAIL` / `_MAX_ROWS` | 1 / 36 | one MoE tail kernel for 1-36 rows | keep | - |
| `TF_ERGO_MOE_TP4`, `TF_ERGO_TP4_HSTRIPE` | 1, 1 | expert sharding; stripes avoid expert sums | keep | - |
| `TF_ERGO_FUSE_MOE_ROCE` / `_MAX_ROWS`, `TF_ERGO_TP4_PACK_SH_MAX_ROWS`, `TF_ERGO_DEC_SHARED_AR_ROWS` | 1/4, 1, 2 | inactive under the stripe layout | - | - |
| `TF_ERGO_SHARDED_SAMPLE_DIST`, `TF_ERGO_DIST_NUCLEUS`, `TF_ERGO_DIST_NUC_FAST`, `TF_ERGO_SHARDED_SAMPLE_ZERO_UNPACK`, `TF_ERGO_DSPARK_REJ` | 1,1,1,1,0 | sampled rows; greedy rows in mixed steps (1.7) | - | - |
| `TF_ERGO_NO_GRAPH` | unset | eager vs graph | no bit effect expected | - |
| `TF_ERGO_DSPARK_*` (`ADAPTIVE_K`, `AK_*`, `ASYNC`, `CAUSAL`, `Q4`, `Q8_LAYERS`, `FC_Q8`, `LMHEAD_Q4`, `FP8_KV`, `S8_KV`, `TAP_SHIFT`, `WINDOW`, `CONF`, `COUPLED*`, `C128_M16`, `FUSED_SILU`, `CAL_POS`), `TF_ERGO_TREE_*`, `TF_ERGO_C1_*`, `TF_ERGO_CONF_*`, `TF_ERGO_CAL_*`, `TF_ERGO_VERIFY_SLOPE_EMA`, `TF_ERGO_SHARED_PER_S`, `TF_ERGO_ALLOC_SHARED_DRAFTS`, `TF_ERGO_PLAIN_GUARD` | various (`native.zig:2097-2160`, `dspark.zig:261-316, 559-563`) | drafter proposals, verify shapes and scheduling only; no effect on target bits once 1.1-1.6 are fixed | - | - |
| `TF_TP_MAILBOX_MAX_KB` | 256 (recipe 1024) | `roce_max_bytes`: decode reduces on RoCE (rank order) vs NCCL | **≥ 1024** | - |
| `TF_TP_ROCE_RS`, `_RS_2M`, `_RS_CAPPED` | 320 KiB RS on, 2M on, off | transport (both modes are rank order) | any | - |
| `TF_TP_ROCE_SINGLE_KB` | 32 | single vs dual rail (transport) | any | - |
| `TF_TP_ROCE_FAST`, `_POLLERS`, `_STAGGER_NS`, `_BLOCKS`, `_SEL_CQ`, `_FOLLOWER_SYS`, `_CPU` | recipe FAST=1 | polling/transport | any | - |
| `TF_TP_ROCE_RELAY` / `_MAX_KB` | 0 / 64 | relay caps `fits`; big decode reduces go to NCCL | keep 0 | - |
| `TF_TP_ROCE_RING_AR` | 0 | ring sum when not routed (order by size) | keep 0 | - |
| `TF_TP_ROCE_FALLBACK` | recipe nccl | all reduces on NCCL if RoCE start fails | prefer `error` for exact runs | - |
| `TF_COMM_BACKEND` | recipe roce | RoCE vs NCCL/mailbox | roce | - |

### Prompt-only (relevant only with a future prompt cache)

`TF_ERGO_PREFILL_PIPELINE` (1), `_L0_PIPE` (1), `_L63_PIPE` (1), `_2PHASE` (1), `_DYN_EXDN` (1), `_K_DEFER` (256),
`TF_ERGO_M0` (0), `_MB1_SPLIT` (640), `_ATTN_SPLITK` (1), `_SHUP_FUSED` (1), `_W8A8` (1, **PD**), `_W8A8_FUSED` (1, **PD**),
`_W8A8_QKV` (1, **PD**), `TF_ERGO_FUSED_S8` (1), `_FP8_QK` (1, **P4**), `_FP8_PV` (0; forced 0 under KV5), `_FP8_EXL3` (1, **MP**),
`TF_ERGO_KV5_FP8_QK` (1, **P4/FS**: 0 turns off prompt FP8 QK and split-K), `TF_ERGO_TP4_PREFILL_ROCE_RS` (0),
`TF_ERGO_TP4_PINGPONG` (1), `_PP_MIN_ROWS` (0 → 1536/2048), `_SPLIT_QKV` (1), `_ROWQ_FFN` (1). Defaults are at
`forward.zig:549-604`.

## 4. Harness: none exists for Ergo; a minimal one

No Ergo test binary or subcommand exists. `zig/build/ergo.zig` builds only the module; the family has no tests beyond
`config`. The Inkling `passes` harness (our patch 0091, `engine_main.zig`) is not in this tree. The closest hook is
`Lanes.measure` (`native.zig:426`). It already runs on rank 0 after load, drives `promptChunk`, `forwardGreedy` and
`copyPrefix`, and the follower ranks replay automatically through the plan link (`engine.zig:428-599`).

**Hook:** at the top of `measure()` (or in `open()` after `Engine.init`), if `TF_ERGO_ROWINV=<ids.json>` is set on rank 0,
run the arms below, print PASS/FAIL per arm, send `Op.stop` and exit. Launch with the normal `start.sh` and the env
added to `common_env`. Ranks 1-3 need no change. Only issue engine calls that broadcast (`promptChunk`,
`forwardGreedy`, `forwardSample`, `copyPrefix`, `compactKv`). Reads are rank-0 device-to-host copies after the call has
synchronized.

**One helper in forward.zig:** `readRows(s, which, rows, dst)` copying `m.b.normed` (final-norm hidden, `[rows, 8192]`
BF16, the LM head input, `forward.zig:7870`) and `m.b.partial` (rank-0 F32 logits shard, `[rows, 65536]`, after
`.argmax` mode) to the host. Compare: hidden bits, logits bits, argmax ids.

**Arms** (pre-tokenized texts; one shorter than 4096 and one longer than 4096 to flip `ab`; slot 0 under test, slots
1-3 as neighbors made by `copyPrefix` of other texts):
1. Reference: one prefill, then 32 teacher-forced 1-row decode steps on slot 0. Record hidden/logits per position.
2. Verify windows: the same positions as linear windows of 2, 3, 4, 5, 7 and 9 rows on slot 0 (drafts on vs off).
3. Neighbors: slot 0's row(s) first, middle and last in steps with 1-3 other slots, mixing 1-row and 9-row neighbors
   (flips `attn_kind`), neighbors past 4096 tokens (flips `ab`), and totals up to 36 rows.
4. Head mode: arm 3 through `forwardSample` with `top_k = 1` rules (mixed step) vs argmax.
5. Trees: tree windows with masks, then compaction and 8 more linear rows (expected to fail; documents `TF_ERGO_TREE=0`).
6. Repeat arm 1 (run-to-run, races on the aux streams), and once with `TF_ERGO_NO_GRAPH=1`.
7. Negative control: one prompt token changed must differ.
8. Optional, for a future cache: prefill in passes of 4096..1 and feed the last 8 prompt rows as decode rows, as in
   Inkling's arm set.

Then run it leave-one-out per patch (P1-P4b) and per env switch, as on Inkling. Once it passes, run the server tests
(serial ×10, drafts on/off, 8 concurrent, 8 identical) and a decode/prefill speed table against the defaults.

**Cheap checks before any patch** (no code change): (a) C=1, drafts off (`"draft": false`), serial ×10. By this
reading it should already be 10/10, because the step shape is fixed and kernels are deterministic. A failure points
to a race (aux-stream overlap), not to row invariance. (b) The same with drafts on: expected to fail (learned K and
trees). (c) The startup summary line should report no prompt cache for this family.
