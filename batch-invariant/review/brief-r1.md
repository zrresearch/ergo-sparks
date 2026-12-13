# Review brief: batch-invariant decode for spark-ergo (vLLM V1 plugin, Ergo 1.1T MoE, TP4 over RoCE, GB10 sm_121)

Goal: a request's greedy output (token ids) is the same bits whether it runs alone or beside other requests, with
speculative drafts on or off. Bar: decode batch invariance; prompt rows must also not depend on other requests.
Served settings: max_num_batched_tokens 8192, max_num_seqs 8, async scheduling, prefix caching with
--prefix-cache-retention-interval 8192, DSpark drafter K=7 with adaptive verification, FULL_DECODE_ONLY CUDA graphs
padded to {1,2,4,8,10,12,14,16,20,24,28,32,40,48,56,64} tokens, FP8 KV.

Config under test ("bi7", env): SPARK_ERGO_SM121_FP8_GEMV_MAX_M=0 (dense FP8 = CUTLASS W8A8 for every M),
SPARK_ERGO_BI_LMHEAD_MM=1 + SPARK_ERGO_SM121_INT8_MM=1, SPARK_ERGO_BI_ROUTER=1, SPARK_ERGO_BI_ATTN=1,
SPARK_ERGO_BI_SOLO_PREFILL=1, SPARK_ERGO_BI_PREFIX_ALIGN=8192, SPARK_ERGO_DECODE_RS_MIN_TOKENS=0 (MoE exchange =
sparknet one-shot all-reduce, fixed rank order fp32) with SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES and
_DISPATCH_MAX_BYTES = 10485760, SPARK_ERGO_TP_MOE_PREFILL_RS_MIN_TOKENS=65, SPARK_ERGO_FP8_PREFILL_MIN_TOKENS=65.
(Patch 1, SPARK_ERGO_BI_DENSE_GEMV_ROWS, is superseded and off in bi7.)

Evidence so far: per-kernel row-invariance unit test (target row alone vs at 3 positions in random batches of
M = 2..64): dense CUTLASS-for-all, router persistent matmul, attention fixed form, decode MoE kernel, combine kernels,
LM head int8_mm all PASS; negative control FAILs as it must. Live: short-prompt exact test 112/112 equal (earlier
config). No unit test exists for the scheduler patch (4) or the prefix-cache alignment (5).

Please review the patch series below for: (a) any remaining path where a decode/verify row's bits can depend on
the batch (other requests, step size T, graph padding, row offset, adaptive verify depth, async scheduling
placeholders, preemption/resume, the drafter's verify path); (b) correctness bugs in the scheduler wrapper
(bi_scheduler.py): starvation, deadlock, requests never admitted, interaction with async scheduling, PP gate
(next_decode_eligible_step), max_num_active_reqs restore on exceptions, KV-transfer/waiting queues, finished or
preempted requests; (c) the prefix-cache alignment wrapper (bi_prefix_align.py): side effects of calling
get_computed_blocks twice (block refcounts, touched blocks, stats, events), hybrid/sliding-window groups, the
retention interval; (d) flags whose docs do not match their defaults. Cite file:line.
vLLM source of the image is at ~/research/ergo-sparks/third_party/image-src/vllm (read-only).

=== PATCH SERIES (git diff d7f8397..HEAD) ===
--- 6db6eda BI 7: LM head by the single-pass INT8 tensor-core kernel for every M <= 64 (SPARK_ERGO_BI_LMHEAD_MM, default 0)
Mechanism: the INT8 LM head ran the GEMV up to 16 rows and int8_mm_sm121 above, so a row's logits changed when
the step crossed 16 logit rows. int8_mm computes each row in its own m16n8k16 tile row, so its bits do not depend
on M. With the flag (and SPARK_ERGO_SM121_INT8_MM=1) every M in 1..64 takes int8_mm. Replaces the env-only
INT8_MM=0 fix (GEMV in 16-row passes), which re-streams the 512 MiB shard once per 16 rows.
Unit test (lm_head_mm, M 1..64): row-invariant. Kernel time, 65536 x 8192 shard, one node: int8_mm 2.43-2.56 ms
for M 1..64; GEMV 2.27-2.33 ms per 16-row pass (4.5 ms at 24-32 rows, 9.0 ms at 64).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 1462d19 BI 6: batch-invariant router only on steps of <= 64 rows (SPARK_ERGO_BI_ROUTER_MAX_ROWS, default 64)
Mechanism: with solo prompt steps (BI 4/5) a prompt chunk's rows never share a step with other requests, so
its router need not be batch-invariant; only decode/verify steps (<= 64 rows, the decode graph limit) need
the persistent matmul. Prompt chunks of 65-255 rows go back to cuBLAS (>= 256 already take the FP8 router).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 07b875b BI 5/5: chunk-aligned prefix-cache hits (SPARK_ERGO_BI_PREFIX_ALIGN=<tokens>, default 0)
Mechanism: a cold prompt runs in max_num_batched_tokens chunks from token 0; a hit of h tokens shifts every
later chunk boundary, so a cached prompt's KV and first token differed from the cold run in the last bits.
With the flag a hit is rounded down to a multiple of the alignment (set it to --max-num-batched-tokens), by
looking it up again with max_cache_hit_length at the rounded length; the reused KV is the cold run's own
chunks and the rest has the cold run's boundaries. Hits shorter than one unit are dropped.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 12ea2a9 BI 4/5: solo prompt steps (SPARK_ERGO_BI_SOLO_PREFILL, default 0)
Mechanism: vLLM forms a step from running decodes plus prompt chunks that fit the budget, so a prompt's
rows ran beside other requests' rows and every choice keyed on the step's row count or a row's offset
(ring reduce-scatter shard owner, flash prefill >= 256 rows, FP8 router/norms >= 256, micro-chunk plan)
differed from the same request alone; decode rows in a mixed step took prefill kernels. With the flag a
step with prompt rows holds exactly one request's next chunk, other steps hold only decode/verify rows;
prompt and decode steps alternate when both are pending. Done by gating requests with the scheduler's own
next_decode_eligible_step and capping max_num_active_reqs for one call, then restoring both.
SPARK_ERGO_BI_SOLO_PREFILL_CHECK=1 logs any step that breaks the rule.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 43610be BI 3/5: one attention form for every decode/verify launch (SPARK_ERGO_BI_ATTN, default 0)
Mechanism: the sm121 Triton attention picked BLOCK_M 16 vs 64 by max query length, 2D vs windowed 3D on
sliding layers by the batch's max query length, and 32 vs 16 softmax segments on global layers by the
number of sequences/tokens in the batch. With the flag every launch with max query length <= 8 uses
BLOCK_M 64, 2D on sliding layers, and 3D at the full segment count on global layers; a row's KV walk and
split points then depend only on its own sequence. A global decode launch that cannot take 3D warns once.
Unit test (attention_suite, paged FP8 KV, 8 cases incl. q=1 beside q=8): byte-equal to the lone row.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 0aa112e BI 2/5: router logits by vLLM's persistent batch-invariant matmul (SPARK_ERGO_BI_ROUTER, default 0)
Mechanism: the router's torch.mm (fp32 out) goes to cuBLAS, whose kernel/split choice depends on M, so a
row's logits (and in a tie its top-k) changed with batch size. With the flag the router uses
vllm.model_executor.determinism.batch_invariant.matmul_persistent (fixed tile/K order per row), bf16 in,
fp32 out; the transposed gate weight is cached once.
Unit test (router_bi_patch, M 1..64): byte-equal to the lone row.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 05389ff BI 1/5: dense FP8 linears in fixed 16-row W8A16 GEMV slices (SPARK_ERGO_BI_DENSE_GEMV_ROWS, default 0)
Mechanism: at <= gemv_max_m (8) rows the dense FP8 linears ran the W8A16 GEMV; above it, W8A8 per-token
FP8 activations + CUTLASS, so a row's bits changed when the batch crossed 8 rows. With R > 0 every batch of
at most R rows runs the GEMV in 16-row slices; the GEMV's per-row K order does not depend on M.
Unit test (row_invariance.py dense_fp8, 5 shapes, M 1..64, 3 positions): byte-equal to the lone row.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

diff --git a/spark_ergo/vllm_plugin/__init__.py b/spark_ergo/vllm_plugin/__init__.py
index b9dd9fb..7dc2901 100644
--- a/spark_ergo/vllm_plugin/__init__.py
+++ b/spark_ergo/vllm_plugin/__init__.py
@@ -165,6 +165,14 @@ def register() -> None:
     _install_kv_alloc_cache_flush_patch()
     _install_dspark_cache_backed_blocks_patch()
     _install_dspark_dist_topk_patch()
+    if os.environ.get("SPARK_ERGO_BI_SOLO_PREFILL", "0") == "1":
+        from spark_ergo.vllm_plugin.bi_scheduler import install_bi_scheduler_patch
+
+        install_bi_scheduler_patch()
+    if os.environ.get("SPARK_ERGO_BI_PREFIX_ALIGN", "0") not in ("", "0"):
+        from spark_ergo.vllm_plugin.bi_prefix_align import install_bi_prefix_align_patch
+
+        install_bi_prefix_align_patch()
     install_prefill_profiler()
     install_decode_profiler()
 
diff --git a/spark_ergo/vllm_plugin/bi_prefix_align.py b/spark_ergo/vllm_plugin/bi_prefix_align.py
new file mode 100644
index 0000000..3af914d
--- /dev/null
+++ b/spark_ergo/vllm_plugin/bi_prefix_align.py
@@ -0,0 +1,61 @@
+"""Batch-invariant prefix caching: chunk-aligned hits (`SPARK_ERGO_BI_PREFIX_ALIGN=<tokens>`, default 0 = off).
+
+A cold prompt is computed in chunks of `max_num_batched_tokens` starting at token 0. A prefix-cache hit of h tokens
+starts the computation at h, so every later chunk has different boundaries (and row offsets, and step sizes) than the
+cold run, and the prompt's KV and first token differ in the last bits. With this patch a hit is rounded down to a
+multiple of the given alignment (set it to `--max-num-batched-tokens`): the reused KV is the cold run's own chunks,
+and the remaining chunks have the cold run's boundaries, so a cached prompt reproduces the cold prompt's bits.
+Hits shorter than one alignment unit are dropped (those prompts recompute from token 0).
+
+Mechanism: wrap `KVCacheManager.get_computed_blocks`; when the hit is not aligned, look it up again with
+`max_cache_hit_length` set to the rounded-down length (the same bound the scheduler already passes for other limits).
+"""
+
+from __future__ import annotations
+
+import logging
+import os
+from typing import Any
+
+logger = logging.getLogger("vllm.spark_ergo.bi_prefix_align")
+
+_PATCHED = False
+
+
+def alignment() -> int:
+    try:
+        return max(0, int(os.environ.get("SPARK_ERGO_BI_PREFIX_ALIGN", "0") or 0))
+    except ValueError:
+        return 0
+
+
+def install_bi_prefix_align_patch() -> bool:
+    global _PATCHED
+    if _PATCHED:
+        return True
+    align = alignment()
+    if align <= 0:
+        return False
+    from vllm.v1.core.kv_cache_manager import KVCacheManager
+
+    orig = KVCacheManager.get_computed_blocks
+
+    def get_computed_blocks(self: Any, request: Any, max_cache_hit_length: int | None = None) -> Any:
+        blocks, n, boundary = orig(self, request, max_cache_hit_length)
+        for _ in range(4):
+            if n % align == 0:
+                return blocks, n, boundary
+            bound = (n // align) * align
+            if bound <= 0:
+                return self.empty_kv_cache_blocks, 0, 0
+            blocks, n, boundary = orig(self, request, bound)
+        if n % align == 0:
+            return blocks, n, boundary
+        logger.warning("SPARK_ERGO_BI_PREFIX_ALIGN: hit %d not aligned to %d after retries; dropping it", n, align)
+        return self.empty_kv_cache_blocks, 0, 0
+
+    KVCacheManager.get_computed_blocks = get_computed_blocks
+    _PATCHED = True
+    logger.info("spark-ergo: SPARK_ERGO_BI_PREFIX_ALIGN=%d: prefix-cache hits rounded down to chunk boundaries", align)
+    print(f"[spark-ergo] SPARK_ERGO_BI_PREFIX_ALIGN={align}: chunk-aligned prefix-cache hits", flush=True)
+    return True
diff --git a/spark_ergo/vllm_plugin/bi_scheduler.py b/spark_ergo/vllm_plugin/bi_scheduler.py
new file mode 100644
index 0000000..58863ae
--- /dev/null
+++ b/spark_ergo/vllm_plugin/bi_scheduler.py
@@ -0,0 +1,99 @@
+"""Batch-invariant scheduling: solo prompt steps (`SPARK_ERGO_BI_SOLO_PREFILL=1`, default off).
+
+vLLM V1 forms a step from running decodes plus whatever prompt chunks fit the token budget, so a request's prompt
+rows run beside other requests' rows and every kernel choice that keys on the step's row count (or on a row's
+offset in the step, e.g. the TP4 FP8 ring reduce-scatter's shard order) differs from the same request alone. With
+this patch a step that holds prompt rows holds exactly one request's next prompt chunk and nothing else; all other
+steps hold only decode/verify rows. A prompt chunk then has the same row count, offsets and chunk boundaries
+whether the request runs alone or beside others (the budget is always the full `max_num_batched_tokens`).
+
+Policy when both prompt work and decodes are pending: alternate prompt and decode steps, so neither starves.
+Mechanism (no scheduler code copied): before calling the original `Scheduler.schedule`, requests that must not run
+this step get `next_decode_eligible_step` past the step (the PP/async gate the scheduler already honors for every
+running request), and `max_num_active_reqs` caps admission of waiting requests to zero or one. Both are restored
+after the call. AsyncScheduler inherits `schedule`, so one patch covers both.
+"""
+
+from __future__ import annotations
+
+import logging
+import os
+from typing import Any
+
+logger = logging.getLogger("vllm.spark_ergo.bi_scheduler")
+
+_PATCHED = False
+
+
+def enabled() -> bool:
+    return os.environ.get("SPARK_ERGO_BI_SOLO_PREFILL", "0") == "1"
+
+
+def _prompt_pending(req: Any) -> bool:
+    """True while a running request still has prompt rows to compute."""
+    return bool(getattr(req, "is_prefill_chunk", False)) or req.num_computed_tokens < req.num_prompt_tokens
+
+
+def install_bi_scheduler_patch() -> bool:
+    global _PATCHED
+    if _PATCHED:
+        return True
+    if not enabled():
+        return False
+    from vllm.v1.core.sched.scheduler import Scheduler
+
+    orig_schedule = Scheduler.schedule
+
+    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
+        if not getattr(self, "_bi_checked", False):
+            self._bi_checked = True
+            if getattr(self.scheduler_config, "long_prefill_token_threshold", 0):
+                # the threshold applies only when more than one request is eligible, so chunk sizes would depend on load
+                logger.warning("SPARK_ERGO_BI_SOLO_PREFILL: long_prefill_token_threshold is set; chunk sizes then vary with load")
+        running = list(self.running)
+        prompt_running = [r for r in running if _prompt_pending(r)]
+        decodes = [r for r in running if not _prompt_pending(r)]
+        waiting = len(self.waiting) > 0
+        prompt_work = bool(prompt_running) or waiting
+        last = getattr(self, "_bi_last_mode", "D")
+        if prompt_work and decodes:
+            mode = "D" if last == "P" else "P"
+        elif prompt_work:
+            mode = "P"
+        else:
+            mode = "D"
+        # schedule() increments current_step before it tests the gate, so +2 keeps a hidden request out of this step
+        gate = self.current_step + 2
+        cap = self.max_num_active_reqs
+        if mode == "P":
+            target = prompt_running[0] if prompt_running else None
+            hide = [r for r in running if r is not target]
+            # admit no new request when a running prompt is the target, else at most one
+            new_cap = min(cap, len(running) + (0 if target is not None else 1))
+        else:
+            hide = prompt_running
+            new_cap = min(cap, len(running))  # decode step: admit nothing
+        saved = [(r, r.next_decode_eligible_step) for r in hide]
+        for r in hide:
+            r.next_decode_eligible_step = gate
+        self.max_num_active_reqs = new_cap
+        try:
+            out = orig_schedule(self, *args, **kwargs)
+        finally:
+            for r, v in saved:
+                r.next_decode_eligible_step = v
+            self.max_num_active_reqs = cap
+        self._bi_last_mode = mode
+        if os.environ.get("SPARK_ERGO_BI_SOLO_PREFILL_CHECK", "0") == "1":
+            sched = getattr(out, "num_scheduled_tokens", {}) or {}
+            pr = [rid for rid in sched if (r := self.requests.get(rid)) is not None
+                  and r.num_computed_tokens - sched[rid] < r.num_prompt_tokens]
+            if pr and len(sched) > 1:
+                logger.warning("BI solo prefill violated: step has %d requests, prompt rows from %s", len(sched), pr)
+        return out
+
+    Scheduler.schedule = schedule
+    _PATCHED = True
+    logger.info("spark-ergo: SPARK_ERGO_BI_SOLO_PREFILL=1: a step with prompt rows holds one request's chunk only")
+    print("[spark-ergo] SPARK_ERGO_BI_SOLO_PREFILL=1: solo prompt steps (batch-invariant scheduling)", flush=True)
+    return True
diff --git a/spark_ergo/vllm_plugin/dspark_exl3_model.py b/spark_ergo/vllm_plugin/dspark_exl3_model.py
index faa0933..e08afac 100644
--- a/spark_ergo/vllm_plugin/dspark_exl3_model.py
+++ b/spark_ergo/vllm_plugin/dspark_exl3_model.py
@@ -178,6 +178,26 @@ class _DSparkFP8LinearMethod(LinearMethodBase):
             )
 
             m_total = x_2d.shape[0]
+            # Batch-invariant LM head (SPARK_ERGO_BI_LMHEAD_MM=1, default off): every M in 1..64 takes the single-pass
+            # INT8 tensor-core kernel (one m16n8k16 tile per 16 rows; a row's sum does not depend on the other rows),
+            # instead of the GEMV up to 16 rows and int8_mm above. Unit test: row-invariant for M 1..64; 2.4-2.5 ms
+            # flat on the 65536 x 8192 shard vs GEMV 2.3 ms per 16-row pass.
+            if (
+                os.environ.get("SPARK_ERGO_BI_LMHEAD_MM", "0") == "1"
+                and m_total <= 64
+                and os.environ.get("SPARK_ERGO_SM121_INT8_MM", "0") == "1"
+            ):
+                from spark_ergo.vllm_plugin.int8_mm_sm121 import (
+                    int8_mm_sm121,
+                    supports as int8_mm_supports,
+                )
+
+                x_c = x_2d.contiguous()
+                if int8_mm_supports(x_c, self.w_fp8_t, self.w_scale_t, bias):
+                    out = int8_mm_sm121(
+                        x_c, self.w_fp8_t, self.w_scale_t, bias=bias, out_dtype=target_dtype
+                    )
+                    return out.reshape(*orig_shape[:-1], out.shape[-1])
             if m_total <= FP8_GEMV_MAX_M:
                 out = int8_gemv_sm121(
                     x_2d.contiguous(), self.w_fp8_t, self.w_scale_t, bias=bias, out_dtype=target_dtype
diff --git a/spark_ergo/vllm_plugin/ergo_exl3_model.py b/spark_ergo/vllm_plugin/ergo_exl3_model.py
index 2951b88..6e53f15 100644
--- a/spark_ergo/vllm_plugin/ergo_exl3_model.py
+++ b/spark_ergo/vllm_plugin/ergo_exl3_model.py
@@ -897,6 +897,26 @@ class ErgoExl3TPMoEFeedForward(ErgoMoEFeedForward):
             return ergo_route(
                 router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
             )
+        if (
+            os.environ.get("SPARK_ERGO_BI_ROUTER", "0") == "1"
+            and x.is_cuda
+            # decode/verify steps only: prompt chunks run solo (SPARK_ERGO_BI_SOLO_PREFILL), so their rows do not
+            # depend on other requests and keep the faster cuBLAS router
+            and x.shape[0] <= int(os.environ.get("SPARK_ERGO_BI_ROUTER_MAX_ROWS", "64") or 64)
+        ):
+            # Batch-invariant router (default off): vLLM's persistent Triton matmul uses one tile shape and one
+            # K order for every M (cuBLAS picks its algorithm by M). BF16 products, FP32 accumulation and output,
+            # as torch.mm(out_dtype=float32).
+            from vllm.model_executor.determinism.batch_invariant import matmul_persistent
+
+            gk_t = getattr(self, "_bi_gate_t", None)
+            if gk_t is None or gk_t.device != x.device:
+                gk_t = self.gate_kernel.t().contiguous()
+                self._bi_gate_t = gk_t
+            router_logits = matmul_persistent(x.contiguous(), gk_t, out_dtype=torch.float32)
+            return ergo_route(
+                router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
+            )
         router_logits = torch.mm(x, self.gate_kernel.t(), out_dtype=torch.float32)
         return ergo_route(
             router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
diff --git a/spark_ergo/vllm_plugin/ergo_exl3_quant.py b/spark_ergo/vllm_plugin/ergo_exl3_quant.py
index 3fe1003..9102ab9 100644
--- a/spark_ergo/vllm_plugin/ergo_exl3_quant.py
+++ b/spark_ergo/vllm_plugin/ergo_exl3_quant.py
@@ -99,6 +99,14 @@ def use_torch_scaled_mm(mode: str, m: int, k: int, n: int) -> bool:
     return mode == "1" or (k >= 8192 and n == 2560)
 
 
+def _bi_dense_gemv_rows() -> int:
+    """SPARK_ERGO_BI_DENSE_GEMV_ROWS (0 = off): batches up to this many rows run the W8A16 GEMV in 16-row slices."""
+    try:
+        return max(0, int(os.environ.get("SPARK_ERGO_BI_DENSE_GEMV_ROWS", "0") or 0))
+    except ValueError:
+        return 0
+
+
 @functools.cache
 def fp8_per_token_linear_method_cls() -> type:
     """Build `ErgoFp8PerTokenLinearMethod` on first use.
@@ -158,6 +166,27 @@ def fp8_per_token_linear_method_cls() -> type:
             x_2d = x.reshape(-1, x.shape[-1]).contiguous()
             m, k = x_2d.shape
             n = w_t.shape[1]
+            # Batch-invariant decode (SPARK_ERGO_BI_DENSE_GEMV_ROWS=R, default 0 = off): every batch of at most
+            # R rows takes the W8A16 GEMV in fixed 16-row slices, so a row gets the same bits at any batch size
+            # (the GEMV's per-row K order does not depend on M; the W8A8 CUTLASS path quantizes activations).
+            bi_rows = _bi_dense_gemv_rows()
+            if bi_rows and m <= bi_rows and fp8_gemv_sm121.supports(
+                x_2d[: min(m, fp8_gemv_sm121.MAX_M)], w_t, w_scale, bias, fp8_gemv_sm121.MAX_M
+            ):
+                dest = (
+                    out
+                    if (out is not None and out.dtype == x.dtype and out.is_contiguous() and out.numel() == m * n)
+                    else torch.empty((m, n), dtype=x.dtype, device=x.device)
+                )
+                dv = dest.view(m, n)
+                step = fp8_gemv_sm121.MAX_M
+                for i in range(0, m, step):
+                    j = min(i + step, m)
+                    fp8_gemv_sm121.fp8_gemv_sm121(x_2d[i:j], w_t, w_scale, bias, out=dv[i:j])
+                if out is not None and dest.data_ptr() != out.data_ptr():
+                    out.copy_(dv.reshape(out.shape))
+                    return out
+                return dest if out is not None else dv.reshape(*x.shape[:-1], n)
             if m <= self.gemv_max_m and fp8_gemv_sm121.supports(
                 x_2d, w_t, w_scale, bias, self.gemv_max_m
             ):
diff --git a/spark_ergo/vllm_plugin/triton_attn_sm121.py b/spark_ergo/vllm_plugin/triton_attn_sm121.py
index 849ca8a..f810b44 100644
--- a/spark_ergo/vllm_plugin/triton_attn_sm121.py
+++ b/spark_ergo/vllm_plugin/triton_attn_sm121.py
@@ -17,10 +17,12 @@ Enabled when `SPARK_ERGO_SM121_TRITON_ATTN=1`.
 
 from __future__ import annotations
 
+import logging
 import os
 from typing import Any
 
 _PATCHED = False
+_BI_ATTN_WARNED: list[int] = []
 _UNIT_SCALES: dict[Any, Any] = {}
 
 
@@ -181,6 +183,13 @@ def _sm121_fast_unified_attention(orig_fn: Any, *args: Any, **kwargs: Any) -> An
     # Optional M19 prefill tuning: BLOCK_M=128 on local SW<=1024 layers (1.05-1.16x on GB10)
     # and TILE_SIZE=128 on global layers (1.03-1.09x on 16K-38K context).
     block_m = 64 if max_seqlen_q > 1 else 16
+    # Batch-invariant decode (SPARK_ERGO_BI_ATTN=1, default off): every decode/verify launch (max query length
+    # <= MAX_3D_QUERY_LEN) uses one shape whatever the batch holds: BLOCK_M 64, sliding layers in 2D (no window
+    # split), global layers in 3D at the builder's fixed segment count (see patched_build). A row's KV walk and
+    # its split points then depend only on its own sequence.
+    bi_attn = os.environ.get("SPARK_ERGO_BI_ATTN", "0") == "1" and max_seqlen_q <= getattr(tua, "MAX_3D_QUERY_LEN", 8)
+    if bi_attn:
+        block_m = 64
     if max_seqlen_q >= 256 and 0 < sliding_window_val <= 1024:
         local_bm = int(os.environ.get("SPARK_ERGO_SM121_TRITON_LOCAL_BM", "64") or 64)
         if local_bm in (64, 128):
@@ -206,6 +215,17 @@ def _sm121_fast_unified_attention(orig_fn: Any, *args: Any, **kwargs: Any) -> An
     )
     if use_3d and softmax_segm_max.shape[0] < q_in.shape[0]:
         use_3d = False
+    if bi_attn:
+        if sliding_window_val > 0:
+            use_3d = False
+        elif not use_3d and not _BI_ATTN_WARNED:
+            # e.g. a drafter layer without segment buffers; drafts do not change greedy output, so warn once
+            _BI_ATTN_WARNED.append(1)
+            logging.getLogger("vllm.spark_ergo.triton_attn_sm121").warning(
+                "SPARK_ERGO_BI_ATTN: a decode launch on a global layer could not take the 3D split "
+                "(seqs=%d, q rows=%d, fp8 kv=%s); that launch is not batch-invariant",
+                num_seqs, int(q_in.shape[0]), k_is_fp8,
+            )
     # Short sliding windows (<= 1024, e.g. Ergo's 48 local SW=512 layers = 8-9 tiles)
     # run faster in 2D mode during multi-query spec-verify (T=2..8): without WINDOW_SEGMENTS,
     # 3D split-K spreads 0..seq_len across 32 segments so 31 segments do no work and all 9
@@ -427,6 +447,8 @@ def install_sm121_triton_attn_patch() -> None:
                 n_toks = getattr(meta, "num_actual_tokens", None)
                 segs = self.num_par_softmax_segments
                 use_full_segs = n_seqs <= 2 or (n_toks is not None and int(n_toks) <= 9)
+                if os.environ.get("SPARK_ERGO_BI_ATTN", "0") == "1":
+                    use_full_segs = True  # batch-invariant: one segment count for every batch
                 meta.num_par_softmax_segments = segs if use_full_segs else min(segs, 16)
             return meta
 
