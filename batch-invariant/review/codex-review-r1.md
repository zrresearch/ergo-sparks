Verdict: do not sign off yet. The scheduler has a permanent-admission deadlock, and prefix alignment does not cover all cache-hit paths.

### Findings

1. **Critical — requests in KV-transfer queues can become permanently unadmittable.**  
   The wrapper decides whether prompt work exists using only `self.waiting` and then sets the active-request cap to `len(running)` in decode mode ([bi_scheduler.py:53](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:53), [bi_scheduler.py:74](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:74)). vLLM also has `kv_holding_waiting` and `async_kv_waiting` queues ([scheduler.py:239](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:239)); its own request count includes all three ([scheduler.py:3108](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:3108)).  
   
   Concrete deadlock: with no running/plain-waiting requests and one completed remote-KV request, the wrapper chooses decode mode and sets `max_num_active_reqs=0`. vLLM then enters `loads_only` mode and never drains `kv_holding_waiting` ([scheduler.py:1077](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:1077)). The completed request remains there indefinitely even though it is ready for promotion ([scheduler.py:3752](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:3752)). Streaming sessions have a related problem because paused sessions consume active slots even though they are absent from `self.running`.

2. **High — prefix alignment is bypassed by remote and divergent hybrid hits.**  
   The patch only wraps `get_computed_blocks` ([bi_prefix_align.py:41](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_prefix_align.py:41)). Hybrid connectors supporting divergent local hits call `get_computed_blocks_for_connector` directly ([scheduler.py:673](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:673)), whose divergent path does not invoke the wrapper ([kv_cache_manager.py:350](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/kv_cache_manager.py:350)).  
   
   More generally, external cache tokens are added after the aligned local lookup without rounding the total hit ([scheduler.py:1157](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:1157), [scheduler.py:1244](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:1244)). Thus an external hit can still restart computation at an arbitrary offset and change prompt chunking. This is conditional on using a KV connector, but the flag currently claims unconditional alignment.

3. **High — `long_prefill_token_threshold` still makes prompt chunk sizes load-dependent.**  
   The wrapper merely warns when the threshold is nonzero ([bi_scheduler.py:48](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:48)). vLLM computes eligibility from all queued/running requests before applying the temporary gates ([scheduler.py:767](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:767)) and then clips the prompt chunk ([scheduler.py:830](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:830)). That contradicts the documented “always the full budget” behavior at [bi_scheduler.py:6](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_scheduler.py:6). The vLLM default is zero, so bi7 is safe only if nothing overrides it. This should fail configuration or force the threshold off.

4. **High, conditional — BI attention fails open.**  
   Global attention can still decline 3D execution based on sequence count, threshold, or scratch-buffer size ([triton_attn_sm121.py:207](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/triton_attn_sm121.py:207)). With `SPARK_ERGO_BI_ATTN=1`, the code only warns and continues with a launch it explicitly calls non-batch-invariant ([triton_attn_sm121.py:218](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/triton_attn_sm121.py:218)). Under the stated ≤8 sequences/≤64 rows this probably remains inside allocated bounds, but that is not enforced or tested. A bit-exact flag should fail closed or guarantee sufficient buffers.

5. **Medium — repeated prefix lookups emit duplicate and false cache events.**  
   An unaligned hit invokes the original lookup at least twice ([bi_prefix_align.py:43](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/bi_prefix_align.py:43)). In full-report mode, every invocation emits cached-block events ([kv_cache_manager.py:329](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/kv_cache_manager.py:329)). The first call therefore reports blocks later discarded by alignment, and the retained blocks are reported again.  
   
   I did not find a refcount, LRU-touch, or stats duplication: the underlying cache probe is read-only, and stats are recorded later at admission ([scheduler.py:1573](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/sched/scheduler.py:1573)). Use the side-effect-free probe documented at [kv_cache_manager.py:253](~/research/ergo-sparks/third_party/image-src/vllm/v1/core/kv_cache_manager.py:253), followed by one adopting lookup.

6. **Low; superseded/off in bi7 — dense GEMV accepts an `out` tensor on the wrong device.**  
   The slicing path validates dtype, contiguity, and size but not device before handing `out` to a CUDA kernel ([ergo_exl3_quant.py:176](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/ergo_exl3_quant.py:176)). The existing nonsliced path correctly checks `out.device == x.device` ([ergo_exl3_quant.py:193](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/ergo_exl3_quant.py:193)).

### Documentation and tests

The new flags’ stated defaults match their runtime defaults. Two adjacent descriptions are stale:

- The INT8 MM module still says it is for `M > 16`, while BI LM-head dispatch intentionally uses it for `M=1..16` ([int8_mm_sm121.py:1](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/int8_mm_sm121.py:1), [dspark_exl3_model.py:185](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/dspark_exl3_model.py:185)).
- Architecture documentation advertises `SPARK_ERGO_DECODE_RS_MIN_TOKENS=16`, while runtime defaults to `0` and the committed profile uses `8` ([architecture.md:16](~/research/ergo-sparks/third_party/spark-ergo-run/docs/architecture.md:16), [ergo_exl3_model.py:671](~/research/ergo-sparks/third_party/spark-ergo-run/spark_ergo/vllm_plugin/ergo_exl3_model.py:671)).

There are no committed tests for either scheduler or prefix wrapper. The existing LM-head dispatch tests exercise only `SPARK_ERGO_SM121_INT8_MM` and explicitly expect small M to use GEMV ([test_int8_mm_sm121.py:22](~/research/ergo-sparks/third_party/spark-ergo-run/tests/test_int8_mm_sm121.py:22), [test_int8_mm_sm121.py:209](~/research/ergo-sparks/third_party/spark-ergo-run/tests/test_int8_mm_sm121.py:209)). The attention tests do not enable `SPARK_ERGO_BI_ATTN`.

Minimum additions before sign-off:

- Scheduler state-machine tests covering all three waiting queues, completed async KV, paused/resumed streaming sessions, blocked grammar requests, PP gates, preemption, empty steps, and exception restoration.
- Prefix tests covering full-report events, external hits, divergent hybrid groups, sliding-window retention, and existing `max_cache_hit_length`.
- Committed dispatch/parity tests for every BI flag at boundary sizes 1/16/17/63/64/65, odd rows, TP ranks, graph padding, and unsupported fallbacks.
- End-to-end async tests with prefix hits, preemption, adaptive K=7 verification, and speculative decoding toggled on/off.

Verification run: 55 selected tests passed, 18 CUDA tests were skipped because torch/GPU support is unavailable here. `git diff --check` passed. No files were modified.