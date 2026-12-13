Not ready for unconditional sign-off. The deployed GB10 configuration looks substantially improved, but there are two flag-boundary correctness gaps and the tests do not yet prove the central claims.

## Findings

1. High — Prefix alignment’s connector fail-closed can be bypassed.

`SPARK_ERGO_BI_PREFIX_ALIGN` is installed independently at [__init__.py:172](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/__init__.py:172), while the connector check only exists inside the scheduler patch at [bi_scheduler.py:53](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:53). That patch is installed only when `SPARK_ERGO_BI_SOLO_PREFILL=1` at [__init__.py:168](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/__init__.py:168).

Therefore, enabling prefix alignment without solo-prefill silently permits a KV connector even though the documentation says the scheduler refuses it at [bi_prefix_align.py:14](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_prefix_align.py:14). Connector/external hits can then remain unaligned.

Move the connector check into prefix-patch installation or a common initialization-time validation.

2. Medium — Both “BI” compute flags can silently fall back to non-BI implementations.

For attention, several target FP8 cases return to stock attention before `SPARK_ERGO_BI_ATTN` is examined: block size, output scale, ALiBi, missing descales, and other gates at [triton_attn_sm121.py:128](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/triton_attn_sm121.py:128). The BI fail-closed is only later at [triton_attn_sm121.py:218](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/triton_attn_sm121.py:218). Configuration drift can therefore silently select stock attention rather than raise.

Likewise, the LM-head comment claims every `M=1..64` uses INT8 MM at [dspark_exl3_model.py:181](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/dspark_exl3_model.py:181), but a failed operand-support check silently falls through to GEMV at [dspark_exl3_model.py:195](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/dspark_exl3_model.py:195). That restores the batch-size-dependent kernel boundary the flag is meant to eliminate.

The reviewed GB10 model appears to satisfy these gates, but fail-closed BI flags should raise when their guaranteed path cannot be used.

3. Medium — `exact_max.py` neither proves 8-sequence verification nor tests bit equality.

Starting eight client threads at [exact_max.py:40](~/research/ergo-sparks/batch-invariant/tools/exact_max.py:40) does not establish that the server produced an 8-sequence, 64-row verify launch. Solo prefills, request timing, draft rejection, and adaptive speculation can result in smaller launches. Nothing records or asserts `num_seqs`, query rows, 3D selection, or fallback count.

It also requests logprobs but discards their values, retaining only token IDs at [exact_max.py:32](~/research/ergo-sparks/batch-invariant/tools/exact_max.py:32). The final comparison at [exact_max.py:60](~/research/ergo-sparks/batch-invariant/tools/exact_max.py:60) will pass when logits/logprobs change bits but the argmax token remains unchanged.

Require server-side shape instrumentation proving at least one `seqs=8, q_rows=64` target launch, zero BI fallbacks, and compare serialized logprob/logit bits—not just generated tokens.

4. Medium — `sched_test.py` does not exercise the BI 8 scheduler fixes it is cited as validating.

The scheduler fixture creates no connector or streaming session and leaves the long-prefill threshold at its default at [sched_test.py:51](~/research/ergo-sparks/batch-invariant/tools/sched_test.py:51). Its cases only add ordinary requests through `add_request` at [sched_test.py:169](~/research/ergo-sparks/batch-invariant/tools/sched_test.py:169).

Consequently, it does not test:

- `kv_holding_waiting` or `async_kv_waiting`, added at [bi_scheduler.py:59](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:59).
- `num_waiting_for_streaming_input`, added at [bi_scheduler.py:62](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:62).
- The nonzero long-prefill rejection at [bi_scheduler.py:48](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:48).
- The prefix-align-plus-connector rejection.
- Prefix alignment’s residual hybrid/sliding-window result.

Those cases need direct state-machine tests for both `Scheduler` and `AsyncScheduler`.

5. Low — A discarded aligned lookup can still emit the cache event identified in round 1.

The initial probe is now read-only, which fixes the ordinary case. But the subsequent adopting lookup happens at [bi_prefix_align.py:55](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_prefix_align.py:55) before the result is checked and potentially discarded at line 58.

In full-report mode, vLLM emits reused-block events inside that call at [kv_cache_manager.py:329](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/kv_cache_manager.py:329). Thus the documented hybrid/sliding-window “still unaligned” case can announce blocks even though this wrapper drops the hit. The common path is resolved; the edge case is not.

## BI 9 assessment

The 64-row sizing is correct for `max_num_seqs=8` and `MAX_3D_QUERY_LEN=8`: [triton_attn_sm121.py:433](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/triton_attn_sm121.py:433). Reallocation occurs during builder initialization, before graph-capture metadata is built at [triton_attn.py:223](~/research/ergo-sparks/third_party/image-src/vllm/v1/attention/backends/triton_attn.py:223), so I found no stale CUDA-graph pointer race.

Setting `_spark_ergo_sm121_32seg` when only the row capacity needs enlargement is correct at [triton_attn_sm121.py:438](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/triton_attn_sm121.py:438). It ensures `patched_build` fixes the segment count even when the segment allocation was already large enough.

The DSpark builder derives its configuration by replacing fields on the target configuration at [utils.py:99](~/research/ergo-sparks/third_party/image-src/vllm/v1/worker/gpu/spec_decode/dspark/utils.py:99), retaining the scheduler’s `max_num_seqs`; I found no drafter TP/rank sizing mismatch.

Raising during warm-up or capture is an appropriate fail-closed outcome. With the enlarged scratch, valid target capture shapes should fit. The early-fallback gap in finding 2 remains.

The INT8 kernel handles odd and partial row tiles correctly: rows beyond `M` are duplicated only for computation and never written, with output stores guarded by `m < m_total` at [int8_mm_sm121.cu:192](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/csrc/int8_mm_sm121.cu:192).

## Round-1 status

The ordinary scheduler queue counting, paused-streaming capacity, long-prefill rejection, output-device check, and normal local-prefix probe are correctly addressed in the code. I found no new ring-wrap or TP-rank bug in those paths.

No committed regression test currently covers the new BI attention behavior or `SPARK_ERGO_BI_LMHEAD_MM`; existing tests still expect small `M` to use GEMV at [test_int8_mm_sm121.py:209](~/research/ergo-sparks/third_party/spark-ergo-run/tests/test_int8_mm_sm121.py:209), and the attention builder test covers the old adaptive 32/16 behavior at [test_decode_overlap_and_attn.py:94](~/research/ergo-sparks/third_party/spark-ergo-run/tests/test_decode_overlap_and_attn.py:94). The external row-invariance test does construct 8-sequence/64-row batches at [row_invariance.py:350](~/research/ergo-sparks/batch-invariant/tools/row_invariance.py:350), but none of `sched_test.py`, `exact_max.py`, or `row_invariance.py` is tracked by this repository or CI.

I could not execute `sched_test.py` in this checkout: it stops immediately with `ModuleNotFoundError: torch`. Therefore, this review does not claim a fresh passing test run.