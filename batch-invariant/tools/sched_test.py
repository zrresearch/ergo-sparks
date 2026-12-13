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


def make_scheduler(async_sched=False, max_seqs=8, blocks=400, threshold=0):
    mc = ModelConfig(model=model_dir(), skip_tokenizer_init=True, max_model_len=4096, dtype="bfloat16")
    sc = SchedulerConfig(max_num_seqs=max_seqs, max_num_batched_tokens=BUDGET, max_model_len=4096,
                         enable_chunked_prefill=True, async_scheduling=async_sched, is_encoder_decoder=False)
    if threshold:
        sc.long_prefill_token_threshold = threshold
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


def run(arrivals, async_sched=False, max_steps=400, explode_at=None, blocks=400):
    """arrivals: list of (step, rid, prompt_tokens, max_tokens). Returns (chunks per rid, steps log, errors)."""
    s = make_scheduler(async_sched, blocks=blocks)
    run.preempted = 0; run.empty_with_decodes = 0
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
        out = s.schedule()
        run.preempted += len(getattr(out, "preempted_req_ids", None) or ())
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
        if not sched and any(r.num_computed_tokens >= r.num_prompt_tokens for r in s.running):
            run.empty_with_decodes = getattr(run, "empty_with_decodes", 0) + 1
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
    if left and os.environ.get("SCHED_DEBUG") == "1":
        for x in [y for y in log if any(k == "E" for k, _ in y[2])][:30] + [("...",)] + log[-4:]:
            print("  ", x)
        for rid in left:
            r = s.requests[rid]
            q = [n for n in ("running", "waiting", "kv_holding_waiting", "async_kv_waiting") if any(getattr(y, "request_id", None) == rid for y in getattr(s, n, []))]
            print(f"   {rid}: status {r.status} computed {r.num_computed_tokens} prompt {r.num_prompt_tokens} tokens {r.num_tokens} "
                  f"gate {r.next_decode_eligible_step} step {s.current_step} queues {q} placeholders {r.num_output_placeholders} "
                  f"is_prefill_chunk {getattr(r, 'is_prefill_chunk', None)} preemptions {r.num_preemptions}")
        print("   free blocks", s.kv_cache_manager.block_pool.get_num_free_blocks(), "cap", s.max_num_active_reqs,
              "last mode", getattr(s, "_bi_last_mode", None))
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
        # tight KV pool: preemption puts requests back into the waiting queues (and kv_holding_waiting when they
        # keep blocks); the solo rule and progress must hold (chunks are not compared: preempted requests recompute)
        _, log, errs = run([(0, k, P[k], 120) for k in ("B", "D", "E")], async_sched, blocks=20, max_steps=1000)
        if run.empty_with_decodes > 0.05 * len(log):
            errs.append(f"{run.empty_with_decodes} empty steps while decodes were running")
        tag = f"{'async' if async_sched else 'sync '} tight KV (20 blocks)"
        print(f"{tag:32s} steps {len(log):3d} preempted {run.preempted} empty-with-decodes {run.empty_with_decodes}  "
              f"{'PASS' if not errs else 'FAIL: ' + '; '.join(errs[:4])}")
        bad += bool(errs)
        for what, mk, conn in (("long_prefill_token_threshold=32", lambda: make_scheduler(async_sched, threshold=32), False),
                               ("KV connector present", lambda: make_scheduler(async_sched), True)):
            try:
                sch = mk(); sch.add_request(req("Z", P["C"], 4))
                if conn:
                    sch.connector = object()  # set after admission bookkeeping; the first schedule() must refuse
                sch.schedule()
                print(f"{'async' if async_sched else 'sync '} refuses {what:24s} FAIL: schedule() ran"); bad += 1
            except RuntimeError as e:
                print(f"{'async' if async_sched else 'sync '} refuses {what:24s} PASS ({str(e)[:70]})")
        _, _, errs = run(cases["arrive while decoding"], async_sched, explode_at=4)
        print(f"{'async' if async_sched else 'sync '} restore after exception       {'PASS' if not errs else 'FAIL: ' + '; '.join(errs[:4])}")
        bad += bool(errs)
    print("SCHED TEST" + (" (negative control, no BI patches)" if NEG else ""), "PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
