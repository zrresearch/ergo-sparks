# Review brief, round 2: batch-invariant decode for spark-ergo (follow-up to your round-1 review)

Round 1 findings and what was done (commit 48a569c, "BI 8"): (1) scheduler counts all waiting queues and paused
streaming sessions; (2)+(3) fail closed on a KV connector with PREFIX_ALIGN and on long_prefill_token_threshold > 0;
(4) BI attention fallback; (5) prefix lookup now probes read-only then adopts once; (6) out-device check. A CPU
state-machine test drives vLLM's Scheduler/AsyncScheduler (batch-invariant/tools/sched_test.py, included below).

New since then (commit 19c46d4, "BI 9"): the attention fallback was real. vLLM sizes the Triton 3D split-K scratch
max_num_seqs x spec query length (8 rows without drafts); a launch of 8 seqs x 2 rows fell back to the 2D kernel,
which the unit test shows is not row-invariant. Now the scratch is sized max_num_seqs x MAX_3D_QUERY_LEN under the
flag and a target (FP8 KV) launch that cannot take 3D raises.

Please review: (a) the BI 8 and BI 9 diffs for correctness (CUDA-graph capture with the enlarged scratch, the
_spark_ergo_sm121_32seg flag now set also when segments were already >= target, raising inside a captured graph or
during warm-up, the drafter's builder), (b) whether the round-1 findings are actually resolved, (c) the tests:
sched_test.py and the exact_max live test design (are 8-seq verify steps really exercised?), (d) anything still able
to make a decode row depend on the batch at <= 8 sequences. Cite file:line.
vLLM source of the image: ~/research/ergo-sparks/third_party/image-src/vllm (read-only).

=== DIFF 1462d19..HEAD (BI 7, 8, 9) ===
--- 19c46d4 BI 9: attention 3D scratch sized for the scheduler's maximum; fail closed on the target (SPARK_ERGO_BI_ATTN)
Mechanism: vLLM sizes the Triton 3D split-K scratch as max_num_seqs x the spec query length. Without drafts that
is 8 rows, so a launch of 8 sequences x 2 rows (seen at the no-draft warm-up, graph capture of T=16) did not fit
and fell back to the 2D kernel, whose KV walk is not the 3D form: such a launch is not batch-invariant. With the
flag the scratch is allocated for max_num_seqs x MAX_3D_QUERY_LEN (8 x 8 = 64) rows, and a target (FP8 KV) decode
launch that still cannot take 3D raises instead of falling back. Drafter layers (BF16 KV) keep the logged warning.
With drafts (K=7) the scratch was already 64 rows; serving steps never exceeded it.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 48a569c BI 8: fixes from the Codex sign-off review (round 1)
- bi_scheduler: prompt work counts every waiting queue (waiting, kv_holding_waiting, async_kv_waiting) and the
  active-request cap counts paused streaming sessions, as vLLM's own admission does (review 1: a request in
  kv_holding_waiting could never be admitted). Fails closed at the first schedule() if
  long_prefill_token_threshold > 0 (review 3: chunk sizes would depend on load) or if SPARK_ERGO_BI_PREFIX_ALIGN
  is set with a KV connector (review 2: connector and external hits are not aligned).
- bi_prefix_align: probe the hit with the coordinator's read-only lookup, then run the adopting lookup once at
  the aligned length (review 5: the first, discarded lookup emitted cache events).
- triton_attn_sm121: the BI fallback warning is logged for each of the first 20 launches, not once, so a gate
  can check that none happens while serving (review 4; the only one seen is the no-draft warm-up, 8 seqs x 2 rows
  against segment buffers sized for 8 rows).
- ergo_exl3_quant (patch 1, superseded): check the out tensor's device (review 6). int8_mm docstring updated.
Test: tools/sched_test.py drives vLLM's Scheduler and AsyncScheduler (CPU, fake runner): solo rule, chunk
boundaries equal to the request alone, aligned hits (192 and 128 of 64-token units), progress, cap/gate restore
after an exception: PASS; the same test without the patches FAILs in all 10 cases (negative control).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

--- 6db6eda BI 7: LM head by the single-pass INT8 tensor-core kernel for every M <= 64 (SPARK_ERGO_BI_LMHEAD_MM, default 0)
Mechanism: the INT8 LM head ran the GEMV up to 16 rows and int8_mm_sm121 above, so a row's logits changed when
the step crossed 16 logit rows. int8_mm computes each row in its own m16n8k16 tile row, so its bits do not depend
on M. With the flag (and SPARK_ERGO_SM121_INT8_MM=1) every M in 1..64 takes int8_mm. Replaces the env-only
INT8_MM=0 fix (GEMV in 16-row passes), which re-streams the 512 MiB shard once per 16 rows.
Unit test (lm_head_mm, M 1..64): row-invariant. Kernel time, 65536 x 8192 shard, spark-dell1: int8_mm 2.43-2.56 ms
for M 1..64; GEMV 2.27-2.33 ms per 16-row pass (4.5 ms at 24-32 rows, 9.0 ms at 64).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016zWwhsDyczWp9Rt7LjSTpe

diff --git a/spark_ergo/vllm_plugin/bi_prefix_align.py b/spark_ergo/vllm_plugin/bi_prefix_align.py
index 3af914d..5540455 100644
--- a/spark_ergo/vllm_plugin/bi_prefix_align.py
+++ b/spark_ergo/vllm_plugin/bi_prefix_align.py
@@ -7,8 +7,12 @@ multiple of the given alignment (set it to `--max-num-batched-tokens`): the reus
 and the remaining chunks have the cold run's boundaries, so a cached prompt reproduces the cold prompt's bits.
 Hits shorter than one alignment unit are dropped (those prompts recompute from token 0).
 
-Mechanism: wrap `KVCacheManager.get_computed_blocks`; when the hit is not aligned, look it up again with
-`max_cache_hit_length` set to the rounded-down length (the same bound the scheduler already passes for other limits).
+Mechanism: wrap `KVCacheManager.get_computed_blocks`. First probe the hit length with the coordinator's read-only
+lookup (the one `get_num_cached_tokens` uses: no references, no allocation, no events), round it down, then run the
+original lookup once with `max_cache_hit_length` set to the rounded length (the bound the scheduler already passes
+for other limits). A result that is still not aligned (e.g. a sliding-window group that cannot end there) is dropped.
+Scope: local prefix-cache hits only. KV-connector paths (`get_computed_blocks_for_connector`, external tokens) are
+not aligned; bi_scheduler refuses to run with a KV connector while this flag is set.
 """
 
 from __future__ import annotations
@@ -41,17 +45,17 @@ def install_bi_prefix_align_patch() -> bool:
     orig = KVCacheManager.get_computed_blocks
 
     def get_computed_blocks(self: Any, request: Any, max_cache_hit_length: int | None = None) -> Any:
-        blocks, n, boundary = orig(self, request, max_cache_hit_length)
-        for _ in range(4):
-            if n % align == 0:
-                return blocks, n, boundary
-            bound = (n // align) * align
-            if bound <= 0:
-                return self.empty_kv_cache_blocks, 0, 0
-            blocks, n, boundary = orig(self, request, bound)
+        if not self.prefix_cache_lookup_enabled(request):
+            return orig(self, request, max_cache_hit_length)
+        bound = request.get_max_cache_hit_length(max_cache_hit_length)
+        _, probe, _ = self.coordinator.find_longest_cache_hit(request.block_hashes, bound)  # read-only
+        aligned = (probe // align) * align
+        if aligned <= 0:
+            return self.empty_kv_cache_blocks, 0, 0
+        blocks, n, boundary = orig(self, request, aligned)
         if n % align == 0:
             return blocks, n, boundary
-        logger.warning("SPARK_ERGO_BI_PREFIX_ALIGN: hit %d not aligned to %d after retries; dropping it", n, align)
+        logger.warning("SPARK_ERGO_BI_PREFIX_ALIGN: hit %d not aligned to %d; dropping it", n, align)
         return self.empty_kv_cache_blocks, 0, 0
 
     KVCacheManager.get_computed_blocks = get_computed_blocks
diff --git a/spark_ergo/vllm_plugin/bi_scheduler.py b/spark_ergo/vllm_plugin/bi_scheduler.py
index 58863ae..f778544 100644
--- a/spark_ergo/vllm_plugin/bi_scheduler.py
+++ b/spark_ergo/vllm_plugin/bi_scheduler.py
@@ -46,14 +46,21 @@ def install_bi_scheduler_patch() -> bool:
 
     def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
         if not getattr(self, "_bi_checked", False):
-            self._bi_checked = True
+            # fail closed on settings that make a prompt's chunks depend on other requests
             if getattr(self.scheduler_config, "long_prefill_token_threshold", 0):
-                # the threshold applies only when more than one request is eligible, so chunk sizes would depend on load
-                logger.warning("SPARK_ERGO_BI_SOLO_PREFILL: long_prefill_token_threshold is set; chunk sizes then vary with load")
+                # applied only when more than one request is eligible, so chunk sizes would depend on load
+                raise RuntimeError("SPARK_ERGO_BI_SOLO_PREFILL needs long_prefill_token_threshold=0")
+            if os.environ.get("SPARK_ERGO_BI_PREFIX_ALIGN", "0") not in ("", "0") and getattr(self, "connector", None) is not None:
+                raise RuntimeError("SPARK_ERGO_BI_PREFIX_ALIGN aligns local prefix-cache hits only; no KV connector allowed")
+            self._bi_checked = True
         running = list(self.running)
         prompt_running = [r for r in running if _prompt_pending(r)]
         decodes = [r for r in running if not _prompt_pending(r)]
-        waiting = len(self.waiting) > 0
+        # every queue a new request can come from (vLLM's get_request_counts covers all of them)
+        waiting = any(len(q) > 0 for q in (self.waiting, getattr(self, "kv_holding_waiting", ()),
+                                           getattr(self, "async_kv_waiting", ())))
+        # paused streaming sessions hold an active slot outside self.running (vLLM counts them the same way)
+        n_active = len(running) + int(getattr(self, "num_waiting_for_streaming_input", 0) or 0)
         prompt_work = bool(prompt_running) or waiting
         last = getattr(self, "_bi_last_mode", "D")
         if prompt_work and decodes:
@@ -69,10 +76,10 @@ def install_bi_scheduler_patch() -> bool:
             target = prompt_running[0] if prompt_running else None
             hide = [r for r in running if r is not target]
             # admit no new request when a running prompt is the target, else at most one
-            new_cap = min(cap, len(running) + (0 if target is not None else 1))
+            new_cap = min(cap, n_active + (0 if target is not None else 1))
         else:
             hide = prompt_running
-            new_cap = min(cap, len(running))  # decode step: admit nothing
+            new_cap = min(cap, n_active)  # decode step: admit nothing
         saved = [(r, r.next_decode_eligible_step) for r in hide]
         for r in hide:
             r.next_decode_eligible_step = gate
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
diff --git a/spark_ergo/vllm_plugin/ergo_exl3_quant.py b/spark_ergo/vllm_plugin/ergo_exl3_quant.py
index 9102ab9..afb7ea4 100644
--- a/spark_ergo/vllm_plugin/ergo_exl3_quant.py
+++ b/spark_ergo/vllm_plugin/ergo_exl3_quant.py
@@ -175,7 +175,8 @@ def fp8_per_token_linear_method_cls() -> type:
             ):
                 dest = (
                     out
-                    if (out is not None and out.dtype == x.dtype and out.is_contiguous() and out.numel() == m * n)
+                    if (out is not None and out.dtype == x.dtype and out.device == x.device and out.is_contiguous()
+                        and out.numel() == m * n)
                     else torch.empty((m, n), dtype=x.dtype, device=x.device)
                 )
                 dv = dest.view(m, n)
diff --git a/spark_ergo/vllm_plugin/int8_mm_sm121.py b/spark_ergo/vllm_plugin/int8_mm_sm121.py
index df65550..2f6c2e3 100644
--- a/spark_ergo/vllm_plugin/int8_mm_sm121.py
+++ b/spark_ergo/vllm_plugin/int8_mm_sm121.py
@@ -1,4 +1,5 @@
-"""SM121 single-pass INT8 W8A16 tensor-core GEMM for the shared INT8 LM head at M > 16.
+"""SM121 single-pass INT8 W8A16 tensor-core GEMM for the shared INT8 LM head at M > 16 (every M <= 64 with
+SPARK_ERGO_BI_LMHEAD_MM=1: a row's sum does not depend on the other rows).
 
 `int8_gemv_sm121` streams the 512 MiB `[N, K]` INT8 weight once per 16 rows of x; this
 kernel streams it once for up to 64 rows. Larger M (e.g. `echo=True` prompt logprobs) runs
diff --git a/spark_ergo/vllm_plugin/triton_attn_sm121.py b/spark_ergo/vllm_plugin/triton_attn_sm121.py
index f810b44..0d6f13e 100644
--- a/spark_ergo/vllm_plugin/triton_attn_sm121.py
+++ b/spark_ergo/vllm_plugin/triton_attn_sm121.py
@@ -218,8 +218,17 @@ def _sm121_fast_unified_attention(orig_fn: Any, *args: Any, **kwargs: Any) -> An
     if bi_attn:
         if sliding_window_val > 0:
             use_3d = False
-        elif not use_3d and not _BI_ATTN_WARNED:
-            # e.g. a drafter layer without segment buffers; drafts do not change greedy output, so warn once
+        elif not use_3d and k_is_fp8:
+            # Fail closed on the target model (FP8 KV): the 2D fallback is not batch-invariant. patched_init sizes the
+            # segment buffers for max_num_seqs x MAX_3D_QUERY_LEN rows under this flag, so a decode/verify launch
+            # within the scheduler's limits always fits.
+            raise RuntimeError(
+                "SPARK_ERGO_BI_ATTN: a target decode launch on a global layer could not take the 3D split "
+                f"(seqs={num_seqs}, q rows={int(q_in.shape[0])}, segment buffer rows={int(softmax_segm_max.shape[0])}, "
+                f"threshold={seq_threshold_3D})"
+            )
+        elif not use_3d and len(_BI_ATTN_WARNED) < 20:
+            # drafter layers (BF16 KV): drafts do not change greedy output; logged (first 20)
             _BI_ATTN_WARNED.append(1)
             logging.getLogger("vllm.spark_ergo.triton_attn_sm121").warning(
                 "SPARK_ERGO_BI_ATTN: a decode launch on a global layer could not take the 3D split "
@@ -419,8 +428,16 @@ def install_sm121_triton_attn_patch() -> None:
             orig_init(self, *args, **kwargs)
             if self.headdim == 128 and self.num_heads_q // max(1, self.num_heads_kv) == 8:
                 target_segs = sm121_attn_segments()
-                if self.num_par_softmax_segments < target_segs:
-                    max_toks = int(self.softmax_segm_max.shape[0])
+                max_toks = int(self.softmax_segm_max.shape[0])
+                bi_rows = 0
+                if os.environ.get("SPARK_ERGO_BI_ATTN", "0") == "1":
+                    # batch-invariant: every decode/verify launch the scheduler can form must fit the 3D scratch
+                    # (vLLM sizes it max_num_seqs x the spec query length: 8 rows without drafts, so the no-draft
+                    # warm-up's 8 seqs x 2 rows fell back to 2D)
+                    bi_rows = int(self.vllm_config.scheduler_config.max_num_seqs) * int(getattr(tua, "MAX_3D_QUERY_LEN", 8))
+                if self.num_par_softmax_segments < target_segs or max_toks < bi_rows:
+                    max_toks = max(max_toks, bi_rows)
+                    target_segs = max(target_segs, self.num_par_softmax_segments)
                     dev = self.softmax_segm_max.device
                     self.num_par_softmax_segments = target_segs
                     self.softmax_segm_output = torch.empty(

=== tools/sched_test.py ===
#!/usr/bin/env python3
"""State-machine test for the batch-invariant scheduler patches (bi_scheduler.py, bi_prefix_align.py), CPU only.

Drives vLLM's real Scheduler (and AsyncScheduler) with a fake model runner (each scheduled request gets one sampled
token per step) on a tiny Llama-shaped config, with chunked prefill (budget 64 tokens, block 16), prefix caching on
and SPARK_ERGO_BI_SOLO_PREFILL=1 + SPARK_ERGO_BI_PREFIX_ALIGN=64. Checks, for several arrival patterns:
  1 solo rule: a step that holds prompt rows holds exactly one request
  2 chunking: every request's prompt chunks (start, length) equal those of the same request run alone (cold), and
    a repeated prompt's chunks start on a 64-token boundary (aligned prefix hit)
  3 progress: every request finishes within a step bound (no starvation or deadlock); decodes are not starved
    while prompts are pending (at most one prompt step between decode steps)
  4 cap restore: max_num_active_reqs and next_decode_eligible_step are unchanged after each schedule() call, also
    when schedule() raises
Prints PASS/FAIL per case; exit code 1 on any failure.
"""
import json, os, sys, tempfile

os.environ["SPARK_ERGO_BI_SOLO_PREFILL"] = "1"
os.environ["SPARK_ERGO_BI_PREFIX_ALIGN"] = "64"
os.environ.setdefault("VLLM_PLUGINS", "")  # do not load the full spark-ergo plugin (GPU code); install patches below

import torch  # noqa: F401
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec as FullAttentionSpec
from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_config_from_groups
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from spark_ergo.vllm_plugin.bi_prefix_align import install_bi_prefix_align_patch
from spark_ergo.vllm_plugin.bi_scheduler import install_bi_scheduler_patch

NEG = os.environ.get("SCHED_NEG") == "1"  # negative control: vLLM's own scheduler, no BI patches; must FAIL
if not NEG:
    assert install_bi_scheduler_patch() and install_bi_prefix_align_patch()
BUDGET, BLOCK = 64, 16


def model_dir():
    d = tempfile.mkdtemp()
    json.dump({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
               "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2, "vocab_size": 1000,
               "max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "torch_dtype": "bfloat16"}, open(f"{d}/config.json", "w"))
    return d


def make_scheduler(async_sched=False, max_seqs=8, blocks=400):
    mc = ModelConfig(model=model_dir(), skip_tokenizer_init=True, max_model_len=4096, dtype="bfloat16")
    sc = SchedulerConfig(max_num_seqs=max_seqs, max_num_batched_tokens=BUDGET, max_model_len=4096,
                         enable_chunked_prefill=True, async_scheduling=async_sched, is_encoder_decoder=False)
    cc = CacheConfig(block_size=BLOCK, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True)
    cc.num_gpu_blocks = blocks
    from vllm.v1.kv_cache_layout import KVCacheLayout
    cc.kv_cache_layout = "LBHNC"
    vc = VllmConfig(model_config=mc, scheduler_config=sc, cache_config=cc)
    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=2, head_size=16, dtype=torch.bfloat16)
    groups = get_global_kv_cache_groups(vc, [{"model.layers.0.self_attn.attn": FullAttentionManager.layer_config(spec)}])
    kv = get_kv_cache_config_from_groups(vc, groups, spec.page_size_bytes * blocks)
    if async_sched:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler as S
    else:
        S = Scheduler
    return S(vllm_config=vc, kv_cache_config=kv, structured_output_manager=StructuredOutputManager(vc), block_size=BLOCK)


try:
    from vllm.utils.hashing import sha256 as _h
except Exception:  # older layout
    import hashlib
    _h = lambda b: hashlib.sha256(b if isinstance(b, bytes) else repr(b).encode()).digest()
try:
    init_none_hash(_h)
except Exception:
    pass
HASHER = get_request_block_hasher(BLOCK, _h)


def req(rid, prompt, max_tokens):
    return Request(rid, prompt, SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True), None,
                   block_hasher=HASHER)


def run(arrivals, async_sched=False, max_steps=400, explode_at=None):
    """arrivals: list of (step, rid, prompt_tokens, max_tokens). Returns (chunks per rid, steps log, errors)."""
    s = make_scheduler(async_sched)
    chunks, log, errs, pending, done = {}, [], [], sorted(arrivals), set()
    last_kind, prompt_streak = None, 0
    inflight = []
    for step in range(max_steps):
        while pending and pending[0][0] <= step:
            _, rid, p, mt = pending.pop(0)
            s.add_request(req(rid, p, mt))
        cap0 = s.max_num_active_reqs
        gates0 = {r.request_id: r.next_decode_eligible_step for r in list(s.running)}
        if explode_at == step:
            orig = s.kv_cache_manager.new_step_starts
            s.kv_cache_manager.new_step_starts = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
            try:
                s.schedule()
                errs.append("explode: schedule() did not raise")
            except RuntimeError:
                pass
            s.kv_cache_manager.new_step_starts = orig
            if s.max_num_active_reqs != cap0:
                errs.append(f"step {step}: cap not restored after exception")
            if any(r.next_decode_eligible_step != gates0.get(r.request_id, r.next_decode_eligible_step) for r in s.running):
                errs.append(f"step {step}: gates not restored after exception")
            continue
        before = {r.request_id: r.num_computed_tokens for r in list(s.running) + list(s.waiting)}
        out = s.schedule()
        if s.max_num_active_reqs != cap0:
            errs.append(f"step {step}: max_num_active_reqs {s.max_num_active_reqs} != {cap0}")
        sched = dict(out.num_scheduled_tokens)
        prompt_rids = []
        for rid, n in sched.items():
            r = s.requests[rid]
            start = r.num_computed_tokens - n  # schedule() already advanced num_computed_tokens
            if start < r.num_prompt_tokens:
                prompt_rids.append(rid)
                chunks.setdefault(rid, []).append((start, n))
        if prompt_rids and len(sched) > 1:
            errs.append(f"step {step}: prompt rows of {prompt_rids} share the step with {sorted(sched)}")
        kind = "P" if prompt_rids else ("D" if sched else "-")
        prompt_streak = prompt_streak + 1 if kind == "P" else 0
        decodes_waiting = any(not (r.num_computed_tokens < r.num_prompt_tokens) for r in s.running if r.request_id not in sched)
        if prompt_streak > 1 and decodes_waiting:
            errs.append(f"step {step}: two prompt steps in a row while decodes wait")
        log.append((step, kind, sorted(sched.items())))
        # fake runner: one token per scheduled request whose prompt is complete after this step
        rids = list(sched)
        sampled = [[7] if s.requests[r].num_computed_tokens >= s.requests[r].num_prompt_tokens else [] for r in rids]
        mro = ModelRunnerOutput(req_ids=rids, sampled_token_ids=sampled)
        if async_sched:
            inflight.append((out, mro))
            if len(inflight) > 1:
                o, m = inflight.pop(0); s.update_from_output(o, m)
        else:
            s.update_from_output(out, mro)
        for rid in list(s.requests):
            pass
        finished = {a[1] for a in arrivals} - set(s.requests)
        done |= finished
        if not pending and not s.requests:
            break
    if async_sched:
        while inflight:
            o, m = inflight.pop(0); s.update_from_output(o, m)
    left = [r for r in s.requests]
    if left:
        errs.append(f"not finished after {max_steps} steps: {left}")
    return chunks, log, errs


def main():
    import random
    rng = random.Random(1)
    P = {k: [rng.randrange(1, 999) for _ in range(n)] for k, n in (("A", 200), ("B", 150), ("C", 40), ("D", 100), ("E", 64))}
    P["A2"] = P["A"][:192] + [5, 6, 7, 8, 9]     # shares 192 tokens with A: aligned hit of 192 (3 x 64)
    P["B2"] = P["B"][:150]                        # same as B: full hit capped at 149 -> aligned 128
    alone = {}
    for k in P:
        c, _, e = run([(0, k, P[k], 8)])
        alone[k] = c[k]
        assert not e, e
    cases = {
        "two at once": [(0, "A", P["A"], 20), (0, "B", P["B"], 20)],
        "arrive while decoding": [(0, "C", P["C"], 30), (3, "A", P["A"], 10), (5, "D", P["D"], 10), (6, "E", P["E"], 10)],
        "five at once": [(0, k, P[k], 12) for k in ("A", "B", "C", "D", "E")],
        "shared prefix + repeat": [(0, "A", P["A"], 6), (0, "B", P["B"], 6), (40, "A2", P["A2"], 6), (40, "B2", P["B2"], 6)],
    }
    bad = 0
    for async_sched in (False, True):
        for name, arr in cases.items():
            chunks, log, errs = run(arr, async_sched)
            for _, rid, p, _ in arr:
                exp = alone[rid] if rid not in ("A2", "B2") else None
                got = chunks.get(rid, [])
                if exp is not None and got != exp:
                    errs.append(f"{rid}: chunks {got} != alone {exp}")
                if rid in ("A2", "B2") and got and got[0][0] % 64:
                    errs.append(f"{rid}: first chunk starts at {got[0][0]}, not 64-aligned")
                if rid == "A2" and got and got[0][0] != 192:
                    errs.append(f"A2: hit {got[0][0]}, expected 192")
                if rid == "B2" and got and got[0][0] != 128:
                    errs.append(f"B2: hit {got[0][0]}, expected 128")
            n_p = sum(1 for x in log if x[1] == "P"); n_d = sum(1 for x in log if x[1] == "D")
            tag = f"{'async' if async_sched else 'sync '} {name}"
            print(f"{tag:32s} steps {len(log):3d} (P {n_p}, D {n_d})  {'PASS' if not errs else 'FAIL: ' + '; '.join(errs[:4])}")
            bad += bool(errs)
        _, _, errs = run(cases["arrive while decoding"], async_sched, explode_at=4)
        print(f"{'async' if async_sched else 'sync '} restore after exception       {'PASS' if not errs else 'FAIL: ' + '; '.join(errs[:4])}")
        bad += bool(errs)
    print("SCHED TEST" + (" (negative control, no BI patches)" if NEG else ""), "PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()

=== tools/exact_max.py ===
#!/usr/bin/env python3
"""Exact test at the server's maximum concurrency (max_num_seqs = 8) and beyond it (queued admission).

  exact_max.py --url URL --api-key-file F --tag TAG [--out DIR] [--tokens 160]

10 prompts (the 5 exact-test prompts + 5 more), T=0, seed 7, server-default reasoning, token ids from logprobs:
  serial     each prompt alone (the reference)
  conc8      prompts 0-7 at once (8 sequences: with drafts K=7, verify steps of up to 64 rows)
  same8      8 copies of prompt 0 at once
  conc10     all 10 at once (8 run, 2 wait and join while the others decode)
  conc8x2    two rounds of conc8 started 2 s apart (16 requests; admission while 8 decode)
Every reply must equal its prompt's serial reply.
"""
import argparse, json, os, sys, threading, time, urllib.request
sys.path.insert(0, "~/research/ergo-sparks/tools")
from api_gates import EXACT_PROMPTS

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--api-key-file"); ap.add_argument("--tag")
ap.add_argument("--out", default="~/research/ergo-sparks/batch-invariant/logs/gate"); ap.add_argument("--tokens", type=int, default=160)
a = ap.parse_args()
KEY = open(a.api_key_file).read().strip().removeprefix("VLLM_API_KEY=")
H = {"content-type": "application/json", "authorization": f"Bearer {KEY}"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers=H), timeout=60))["data"][0]["id"]
P = list(EXACT_PROMPTS) + [
    "Explain in four sentences why the sky looks blue at noon and red at sunset.",
    "Write a Python function that merges two sorted lists into one sorted list, with a short docstring.",
    "List the first twelve prime numbers, then give their sum.",
    "Summarize the plot of a heist story set on a train, in one paragraph, without naming any real film.",
    "What are three differences between TCP and UDP? Answer as a short bulleted list."]


def chat(i):
    b = {"model": MODEL, "messages": [{"role": "user", "content": P[i]}], "max_tokens": a.tokens, "temperature": 0, "seed": 7,
         "logprobs": True, "top_logprobs": 1, "return_tokens_as_token_ids": True}
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), H), timeout=3600))
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    return [int(str(t["token"]).split(":", 1)[1]) if str(t["token"]).startswith("token_id:") else t["token"] for t in lp]


def together(ids, stagger=None):
    out = [None] * len(ids)
    th = [threading.Thread(target=lambda k=k: out.__setitem__(k, chat(ids[k]))) for k in range(len(ids))]
    for k, t in enumerate(th):
        if stagger and k == stagger[0]:
            time.sleep(stagger[1])
        t.start()
    [t.join() for t in th]
    return list(zip(ids, out))


ref = {i: chat(i) for i in range(len(P))}
conds = {"conc8": together(list(range(8))), "same8": together([0] * 8), "conc10": together(list(range(10))),
         "conc8x2": together(list(range(8)) + list(range(2, 10)), stagger=(8, 2.0))}
bad = 0; n = 0
print(f"## exact_max {a.tag} model={MODEL} tokens={a.tokens}")
for c, rows in conds.items():
    diffs = []
    for k, (i, toks) in enumerate(rows):
        n += 1
        if toks != ref[i]:
            j = next((q for q in range(min(len(toks), len(ref[i]))) if toks[q] != ref[i][q]), min(len(toks), len(ref[i])))
            diffs.append(f"#{k}(prompt {i})@{j}"); bad += 1
    print(f"{c:8s} {len(rows) - len(diffs)}/{len(rows)} equal to serial" + (f"; DIFF {' '.join(diffs)}" if diffs else ""))
os.makedirs(a.out, exist_ok=True)
json.dump({"ref": ref, "conds": conds}, open(f"{a.out}/{a.tag}-max.json", "w"))
print(f"EXACT_MAX {'PASS' if not bad else 'FAIL'}: {n - bad}/{n} replies equal to serial")
sys.exit(1 if bad else 0)
