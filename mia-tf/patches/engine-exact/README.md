# engine-exact: exact greedy decode for the Ergo TensorFold engine

Eight patches that make a greedy request's output bits independent of what else is in its decode/verify step
(neighbors, the step's row count, drafts on or off, verify depth), plus an in-engine row-invariance check. Every change
sits behind `TF_ERGO_EXACT` (default off). With the flag unset, every branch the engine takes is the one it takes
without these patches; the only additions on that path are a few flag tests, one `has_tree` scan in `Model.decode`,
and a follower head-mode mask of `0x3F` instead of `0x7F` (head modes are 0..7, so nothing changes).

Base: TensorFold `bf1a2eb2` with the recipe's 55 engine patches (`patches/engine` then `patches/engine-mul1`, in
filename order). These patches apply after them, in filename order, with `git apply`. Nothing here was compiled or
run: there is no Zig toolchain for this host. The series was written against Zig 0.17 syntax as the tree uses it, and
the std calls in the new file were checked against the Zig 0.17.0 standard library source.

Files touched: `zig/src/families/ergo/forward.zig`, `engine.zig`, `native.zig`, and a new `rowinv.zig`. No CUDA
source changes: every piece reroutes to kernels the recipe already builds.

## Wiring it into the image and the launcher

- Dockerfile: after the `engine-mul1` patches, add `patches+=(/opt/tf-patches/engine-exact/*.patch)` and
  `COPY patches/engine-exact/ /opt/tf-patches/engine-exact/` (both build stages that list the patches, so the
  patch hash label covers them).
- `start.sh` forwards only listed variables. Add `TF_ERGO_EXACT`, `TF_ERGO_EXACT_SKIP`, `TF_ERGO_ROWINV` and
  `TF_ERGO_ROWINV_OUT` to `common_env`. Every rank reads `TF_ERGO_EXACT` from its own environment, so it must be the
  same on all four (a follower that receives a p5 step without p5 stops with `BadPlanOp`).
- Keep the recipe's `TF_TP_MAILBOX_MAX_KB=1024`, `TF_ERGO_LMHEAD_PACK_Q8=1`, `TF_ERGO_TP4_FUSE_MAX_ROWS=36` and
  `TF_ERGO_ROCE_SUM=1`; prefer `TF_TP_ROCE_FALLBACK=error` for exact runs (an NCCL fallback changes every reduce).

## The flag

`TF_ERGO_EXACT=1` turns on all pieces. `TF_ERGO_EXACT_SKIP=<comma list>` turns single pieces off for leave-one-out
runs; the names are `p0, p1, p2, p3, p4a, p4b, p5` (an unknown name is logged and ignored). Rank 0 logs
`ergo exact: TF_ERGO_EXACT=1, pieces p0,p1,...` at load. The settings live in `forward.zig` (`pub const Exact`,
read once in `Model.init` next to the other `TF_ERGO_*` settings) and are reachable as `e.model.exact`.

## The patches

**0001-ergo-exact-flag-p0.patch (flag, P0).** Adds `Exact` (the flag, the skip list, `list()` for log lines) and the
`Model.exact` field. P0 forces `TF_ERGO_Q8_FAST_DEC` off (`m.q8_fast_dec = false` in `Model.init`, so the gv and c128
dense kernels by row count are gone) and `TF_ERGO_TREE` off (`Lanes.tree_enable = false` in `native.zig open`, so no
tree verify rows, masks or KV moves), with one rank-0 log line naming the ones that were on. The RoCE rank-order sums
are left alone (variance map 1.8). `warnExactReduces` logs a warning when any decode step of up to 36 rows could leave
the fused RoCE reduce + norm kernels: `TF_ERGO_ROCE_FUSE=0`, a mailbox under 36 x 8192 x 2 B = 576 KiB, a RoCE slot
that cannot take it (`canFuse`, which also covers `TF_TP_ROCE_RELAY`), a hidden-stripe tail that cannot fuse 36 rows
(`canFuseErgoTp4Hstripe`), `TF_ERGO_TP4_FUSE_TAIL=0` or `TF_ERGO_TP4_FUSE_MAX_ROWS` under 36, or no RoCE session.
Cost (map): the tree's accepted-length gain, and 5-15% on dense projections at small row counts. Note that
`m.q8_fast_dec` is shared with the DSpark drafter (`runDense`, `runDenseDspark`), so the drafter's 1-16-row dense
projections lose their gv/c128 kernels too. That changes only draft speed (and draft tokens), not target bits.

**0002-ergo-exact-p1-dense-q8-one-row.patch (P1).** In `runDenseActEx`, a 1-row Q8 projection goes to the tc family
that takes 2-36 rows (`ergo_q8_tc_nt2_m4_bf16` / `_relu2_bf16` for bf16 out with n <= 8192, else `ergo_q8_tc_m4_*`),
not `ergo_q8_gemv1_*`. Rows 2-4 stay on tc whatever `TF_ERGO_Q8_TC_SMALL` says. This covers wqkv, wo, the layer-0
dense FFN (relu2 variant) and the shared expert, which runs on the aux stream with `allow_fast_q8 = false`. Checked by
reading `q8_tc_direct_body` (glue.cu): every BM/NT variant runs the same K loop (warp w takes k128 blocks w, w+4, ...;
halves and 16-wide sub-steps in the same order; the BM 32/36 ping-pong path keeps that order) and folds
`red[0] + red[1] + red[2] + red[3]` in order before the scale, so a row's sums do not depend on its tile mates if MMA
rows are independent. All Ergo dense shapes have k % 128 == 0 (8192, 2048) and n <= 8192 (2560, 8192, 2048), so with
P0 every decode row count 1-36 lands in this family. The packed LM head (`q8_tc_packed_body`, every row count <= 36)
has the same property. Cost (map): small; the 1-row tc kernel streams the weights with 4 K-warps instead of gemv1.
P1 also applies to 1-row prompt passes and 1-row drafter projections.

**0003-ergo-exact-p2-router-gemv9.patch (P2).** In decode/verify steps the router logits always come from
`ergo_router_bf16_gemv9` with `grid.y = ceil(rows / 9)` (1..4 for 1..36 rows), not gemv1/4/9 by count and cuBLASLt
(planned per row count) from 10 rows. The kernel takes rows `blockIdx.y * 9 + m` and guards `r < rows`, so grid.y > 1
works without a kernel change; gemv1/4/9 are one template, each row a per-thread `fmaf` chain then two fixed shuffle
trees. Prompt passes keep their path. The selection kernels (sigmoid + bias, top-k with lowest-id ties, weights
normalized and rounded to bf16) were read side by side: `group_r1`, `group_64`, `group_256`, `plan16`, `plan16_256` and
the generic router run the same per-row code. Each also writes the grouping its own expert kernels read, so one
selection kernel for every row count comes with P3 (plan16_256), not here. Cost: about zero by the map; at 10-36 rows
the 4 MiB router weight is read up to 4 times per layer instead of once by cuBLASLt, mostly from L2 (measure it). A
BM = 36 instantiation of the same template would remove the reread if it matters.

**0004-ergo-exact-p3-plan16-experts.patch (P3).** Decode/verify steps of every row count take the plan path the
recipe uses from 17 rows: router `plan16_256` (pick, weights and 16-member plan items in one launch), then
`ergo_exl3_grouped_up_k5_plan_fused` and, with hidden stripes, `ergo_exl3_grp_dn_k5_hs_plan16` (else
`grouped_dn_k5_plan_fused`). The 1-row split-K pair, the 2-5-row grouped/split-K-3 kernels and the 6-16-row stream-K
kernels are no longer reached, and plan32 tiles stay off. Three gates change: `use_plan_dec_pre` and `use_plan_dec`
take `rows >= 17 or exact_plan`; the r1 and r2..16 fused selections step aside when the plan path is on (they come
first in the if-chain); and the 1-row expert branch, which is tested before `use_plan_dec`, now also requires
`!use_plan_dec`. Small row counts were checked by reading: `items_pl = maxu + (P - maxu) / 16` bounds the items for
any P (8 at 1 row), the plan kernels return past `counts[0]`, `plan16_256` takes up to 40 rows, and the plan, `xu`,
`xd` (`[4][P][I]` for the stripe gather) and `ey` buffers are sized for `MAX_ROWS * top_k` members. In the plan
kernels a member's sum is a fixed WK=4 split of K, each warp's MMA chain in k order, folded `red[0..3]` in order, so it
does not depend on its tile mates if MMA rows are independent. Cost (map): the largest piece, maybe 20-40% of expert
time at C=1, since the small-row split-K and stream-K kernels exist to fill 48 SMs and plan16 at 1 row launches about
64 CTAs per projection. A cheaper later option is a shape-only split-K inside plan16.

**0005-ergo-exact-p4a-decode-attention.patch (P4a).** `Model.decode` sets `attn_kind = 2` for every step without tree
rows, so every row, a verify window's too, runs `ergo_attn_decode_q5_tc_qf16`: Q hoisted to FP16 by
`qk_rope_kv_qf16`, FP16 QK, each row over its own causal span `[pos - window + 1, pos]` from `pos_buf[r]`, as a lone
1-row decode row does. Before, any step with a slot of 2+ rows sent every row to the grouped verify kernels
(`ergo_attn_verify_q5_tc_b10[_bf16po][_qfp8]` or `ergo_attn_verify_q5_tc`: FP8 QK over the slot group's span, BF16
partials on global layers past 4K). The group-build kernel is skipped as for any kind-2 step. Linear windows are
correct on the decode kernel because `qk_rope_kv` writes every row's K/V before attention runs (same stream). Tree rows
keep the verify kernels (the decode kernel has no tree mask); P0 turns trees off. Cost (map): about zero at short
context; at long context verify attention reads K/V once per row instead of once per slot group, up to (K+1)x on the
16 global layers.

**0006-ergo-exact-p4b-split-counts.patch (P4b).** Decode/verify attention uses fixed split counts: global layers
`MAX_CHUNKS = 64` and local (sliding 512) layers 16, whatever the bucket (longest position in the step), slot groups
and rows. Before: global 16 at <= 4K, else 64/48/36/24/18 by group count; local 16 for one group, else 8/6 or 12/8/6.
The decode kernel cuts a row's tiles at `total_tiles * ch / n_chunks`, so the count is part of its fold; the merge
folds a given count in a fixed order. Buffers: `po/pm/pl` are `MAX_DECODE_ROWS x local heads x MAX_CHUNKS` and indexed
`[row, head, chunk]`, so 36 rows x 64 chunks fit, and both merge kernels take `n_chunks <= 64` on their warp path.
`chunk_keys` is passed but read by neither the decode nor the verify kernels. Cost (map): about 0.1-0.3 ms a step
(64 mostly empty global chunk CTAs at <= 4K), slightly less balance at C=2..4 past 4K.

**0007-ergo-exact-p5-greedy-head.patch (P5).** A verify step that holds both greedy and sampled streams still runs
`forwardSample` (the sampled rows keep their sampler), but `verifyFn` sets `Engine.exact_argmax`, `forwardSample` sends
plan word bit `0x40` (followers set `Model.plus_argmax` from it), the graph key gets bit `0x100`, and `launchBody` runs,
after the sampler, the head a greedy step runs: the F32 lm_head shard, `ergo_local_argmax_f32`, the 16 B/row gather and
`ergo_merge_argmax` (lowest id on ties), into `ExactHead` buffers allocated only with p5 (9 MiB a rank). The sampler's
`m.b.partial` and `argmax_*` buffers are left alone because the sampling fallbacks read them after the step.
`forwardSample` copies the merged ids into `e.ids` (`Model.exactArgmaxTo`), and `verifyFn` gives greedy windows
`e.ids` instead of their BF16 top_k=1 draw. Cost: one extra lm_head pass in mixed steps only, about 512 MiB of Q8
weights a rank (about 2 ms, estimate), plus one 16 B/row gather. The map's "about zero" assumed the argmax could share
the sampler's lm_head; that needs an F32-to-BF16 conversion kernel and was not done.

**0008-ergo-exact-rowinv-check.patch (harness).** See below.

## The row-invariance check

`TF_ERGO_ROWINV=<ids.json>` (rank 0) runs `rowinv.zig` in `native.zig open` right after `Engine.init`, instead of
`Lanes.measure` and serving. It issues only `promptChunk`, `forwardGreedy` and `forwardSample`, which the followers
replay, so ranks 1-3 run unchanged. Afterwards `release()` sends the followers `Op.stop` and rank 0 exits 0 on PASS,
1 on FAIL (or when the check could not run, with the reason logged).

`ids.json` is `[{"name": "...", "ids": [token ids]}, ...]` with at least one text under 4096 tokens and one over
(`ab` flips at 4096), each short enough for `len + 48 <= context`. The path must be readable inside the container.
It needs `--parallel 2` or more; with 4 slots every mix runs (neighbors on slots 1-3: the longest text, the shortest,
the second; fewer slots skip the mixes that need them).

Each text is the subject on slot 0 in turn. Rows are compared bit for bit on the final-norm hidden state (bf16 [8192],
the lm_head input), the rank-0 F32 logits shard [65536] and the argmax id:

1. reference: one prefill, then 32 teacher-forced 1-row steps (the greedy rollout; its tokens are the feed for every
   other arm)
2. the same 32 positions as linear verify windows of 2, 3, 4, 5, 7 and 9 rows
3. neighbors: slot 0's 1, 4 or 9 rows first, middle or last beside 1-3 neighbor slots of 1 or 9 rows, including a
   neighbor past 4096 tokens and steps of 36 rows (8 mixes)
4. 4 of those mixes through `forwardSample`, slot 0 greedy (verifyFn's top_k=1 rule) and neighbors sampled: with p5
   the F32 head's ids and logits are compared; without it the BF16 draw's ids and the hidden state
5. arm 1 again from a fresh prefill (run to run)
6. negative control: one prompt token changed (the middle one), then the same feed; the rows must differ

Output: up to 16 detail lines for differing rows, one line per arm with the differing positions, per-text lines with
the negative control, and finally `rowinv: PASS|FAIL (N differing arms, negative control seen X/Y)`.
`TF_ERGO_ROWINV_OUT=<path>` writes a JSON summary (per-arm counts, per-text first token and a hash of the reference
rows). Graphs off: run the check a second time with `TF_ERGO_NO_GRAPH=1` on every rank and compare the `ref_hash`
values; switching graphs off on rank 0 alone inside one run would split the ranks' launch paths, so it is not done.

Suggested runs: `TF_ERGO_EXACT=0` (expect FAIL on arms 2-4, which shows the check sees the problem), `TF_ERGO_EXACT=1`
(expect PASS), then `TF_ERGO_EXACT=1 TF_ERGO_EXACT_SKIP=pX` for each piece (leave-one-out), then the server tests
(serial x10 with drafts on and off, 8 concurrent, 8 identical) and a decode/prefill speed table against the defaults.
Runtime is roughly 370 decode steps per text plus graph captures for the new shapes.

## Verification done here

- Every cited line in the variance map that these patches touch was read in `tf-patched` before the change, plus the
  kernels named above (`q8_tc_direct_body`, `q8_tc_packed_body`, `router_bf16_gemv_body`, all six selection kernels,
  `ergo_plan16_wk4wn2_spec`, `ergo_exl3_grp_dn_k6_hs_plan16_body`, `ergo_attn_decode_tc_impl`, the verify b10 head,
  both merges, `tp_roce_multi_ergo_res_norm_rot` and its RS/direct loaders, `canFuseErgoTp4Hstripe`).
- `git apply --check` then `git apply` of 0001..0008 in order on a fresh copy of `tf-patched` (outside a repository,
  and again inside a fresh `git init` of it): all 8 applied, and the result is identical to the `tf-exact` working
  tree.
- A bracket-balance pass over the four changed files. Nothing was compiled.

## Most likely to fail compilation (check these first)

1. `rowinv.zig` as a whole (new file): `std.json.parseFromSlice([]const Entry, ...)`,
   `std.json.Stringify.valueAlloc(a, .{ ... }, .{ .whitespace = .indent_2 })` over an anonymous struct with slices of
   local struct types, `std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(...))` and `.writeFile(io, .{ ... })`,
   `std.hash.Wyhash.init/update/final`, `d.api.cuMemcpyDtoH_v2(slice.ptr, ...)` (Ptr is `?*anyopaque`).
2. `Exact.fromEnv` / `Exact.list`: `inline for` over the tuple `names` with `@field(x, f)` and
   `@memcpy(buf[n..][0..f.len], f)`.
3. `defer e.model.plus_argmax = false;` inside the follower's `.forward` switch prong and in `forwardSample`.
4. `if (stream_rule != null) all_greedy = false else any_greedy = true;` in `verifyFn`.
5. The `else if (m.roce_multi) |rm| { ... } else { ... }` chain in `warnExactReduces`, and its calls of
   `rm.canFuse` / `rm.canFuseErgoTp4Hstripe` through `*const Model`.
6. The graph key `@as(u32, @intFromEnum(head_mode)) | (if (m.plus_argmax) @as(u32, 0x100) else 0)`.
7. "Never mutated" / unused-local errors: `var nb`, `var xb` (only their address is taken), `var neg_arm`,
   `var hasher`, `var c: Check`.

## Most likely to be wrong at run time (the check should show these)

1. P3 at 1-16 rows: the plan16 kernels and the `plan16_256` selection have only run at 17+ rows in decode before.
   Arms 2 and 3 exercise every count from 1 to 36.
2. P4a: the decode kernel has never seen several rows of one slot in one step. Its correctness for later window rows
   rests on `qk_rope_kv` writing all rows' K/V first (same stream), and on the local ring (4608) not wrapping inside
   a window.
3. MMA row independence: P1 and P3 rely on a row's `mma.sync` result not depending on the other rows of its tile. This
   is how the hardware behaves in practice (the Inkling exact mode relied on it too) but it is not documented.
4. P5: an extra gather inside the dist-sample graphs (the RoCE mailbox sees one more op per mixed step on every rank),
   the follower's parse of bit 0x40, and `exactArgmaxTo` reading through the host stage's `out_ids`.
5. P2: `router_bf16_gemv9` has only ever launched with grid.y = 1.
6. The P0 warning is computed in `Model.init`; if the RoCE session's `fuse_abi` is not set by then, it can warn when
   nothing is wrong (a log line only).
7. The harness's neighbor rows rewrite the same positions every step; that is idempotent only if those rows are
   themselves deterministic, which arm 5 checks for slot 0 but not for the neighbors.
8. Speed: P0 and P1 also change the drafter's dense kernels (shared `q8_fast_dec` and `runDenseActEx`), so drafting
   gets slower even though target bits do not depend on it.

## Where the variance map was off or incomplete

- P3 is not one line at `forward.zig:7121`. The 1-row expert branch is tested before `use_plan_dec`, and the r1 and
  r2..16 fused selections come before the plan16 selection in the router's if-chain, so the map's change alone would
  have kept 1-row steps on the r1 kernels. Both needed gates.
- 1.5: the selection kernels are the same per-row math (verified, not "probably"). Unifying them is only meaningful
  together with P3, because each selection kernel also writes the grouping its own expert kernels read.
- 1.4: `TF_ERGO_Q8_TC_SMALL=0` would move 2-4 rows to gemv2/4; P1 ignores it under the flag rather than relying on
  "keep 1".
- 1.8: besides the wo/MoE reduce payload, the hidden-stripe MoE tail (`canFuseErgoTp4Hstripe`) needs the RoCE slot to
  take 36 x 8 x 1024 x 2 B of `xd` and about 580 KiB per epoch, so the 1024 KiB mailbox is required for that too; P0's
  warning checks it.
- 1.9 P5: the change is not in `engine.zig:178-200` alone; it spans `verifyFn`, `forwardSample`, the follower's plan
  parse, the graph key and `launchBody`, and costs one extra lm_head pass rather than about zero.
- P4a with trees left on would give tree rows wrong attention (no mask); the patch keeps tree steps on the verify
  kernels instead of relying on `TF_ERGO_TREE=0` alone.
- Not missed by the map but worth noting: P0's `TF_ERGO_Q8_FAST_DEC=0` reaches the DSpark drafter as well.

No other batch-dependent choice was found on the greedy decode/verify path beyond the map's list: CUDA graphs are
keyed by shape but replay the same launches, the LM head is the packed kernel at every row count, and the RMSNorm in
the fused RoCE kernels is one CTA per row with a fixed 512-thread reduction in both RS and direct modes.
