# Changes to dgpp's shipped configuration (fabsw1)

- 2026-12-11 00:50: `engine.kv_capacity` 481280 -> 393216 (ergo-3.08-w4-kv393k.json). With the template's
  481,280-token pool rank 0 refused to start: plan 114.09 GiB + 1.54 GiB page records = 115.63 GiB against 114.21 GiB
  available on spark-max at that moment (page cache still settling after the 405 GiB pack copy). Settled MemAvailable on
  our nodes is 115.96-116.45 GiB, below the 116.65-116.94 GiB the template was sized on (docs/ergo_plan.md 7.1), which
  would leave 0.33 GiB on spark-dell3. 393,216 tokens saves ~1.1 GiB (13.3 KiB a token). Served ceiling becomes
  393,216 - 10,240 (one 2,048-token prefill chunk's reservation) = 382,976 tokens. Everything else as shipped.
- 2026-12-11 01:10: `engine.kv_capacity` 393216 -> 229376 (ergo-3.08-w4-kv229k.json), coordinator's rule: rank 0
  keeps at least 2 GiB beyond dgpp's own memory plan (an OOM hang on spark-max from a host-side spike is worse than a
  smaller pool). At 393,216 tokens the plan check on spark-max read 114.55 GiB available against 112.98 GiB planned +
  1.53 GiB page records: 0.05 GiB left. 163,840 fewer tokens at 13.3 KiB each frees ~2.08 GiB, so ~2.1 GiB stays free
  (the suggested 327,680 would have left ~0.9 GiB). Served ceiling 229,376 - 10,240 = 219,136 tokens, shared by all
  concurrent requests; 1/2/4-stream decode and prefill up to 32K are unaffected. Every number in BENCHMARK-LOG.md
  states the pool.
- 2026-12-11 01:20: boot at 393,216 failed after 26 min: rank 2 (spark-dell3) refused at once (plan 114.50 GiB incl. page
  records vs 114.08 GiB available there, -0.42 GiB) while rank 0 loaded its weights for 1,583 s before the journal
  noticed. Each rank reads ~2 GiB less "available" at its check than the idle MemAvailable (its own bus buffers and
  runtime). So the 2 GiB rule is applied to the worst rank: `engine.kv_capacity` -> 196608 (ergo-3.08-w4-kv196k.json)
  leaves ~2.1 GiB on spark-dell3 and ~2.5 GiB on spark-max by the same arithmetic. Served ceiling 196,608 - 10,240 =
  186,368 tokens. (229,376 was prepared but never booted.)
- 2026-12-11 04:41: plain-mode boot A for the drafts-off exact check and the needle: ergo-3.08-w4-kv196k.json
  unchanged (FP8 KV, kv_capacity 196,608) with `current.knobs` = `--no-dflash --memory-headroom-gib 2` (no DSpark
  drafter). Without the drafter each rank keeps 6.54-7.89 GiB beyond dgpp's plan. Exact drafts-off == drafts-on;
  needle (fixed test) found up to 138,048 tokens at depths 0.1/0.5/0.9. Stopped 05:32:45.
- 2026-12-11: ergo-3.08-w4-bf16kv-kv163k.json (engine.kv_dtype bf16, kv_capacity 163,840) prepared for an FP8-vs-bf16
  KV needle comparison; not booted, since the fixed needle passed with FP8 KV.
