# spark-ergo batch-invariant decode (operator go 2026-12-12 ~14:10)

Goal: greedy output of a request is the same bits whether it runs alone or beside other requests (spark-ergo
e3ccaf8 + review conditions, Mia 2.50 TP4 on the 4 Dells), with the cost of each piece measured.
Bar: the exact test (serial x2, 2 and 5 concurrent, identical and distinct prompts, drafts on and off) 5/5 equal.

- rounds/R1.md - map of batch-dependent paths, unit test design and results on the current code
- patches/NNNN-*.patch - one change each, behind a flag (default off)
- tools/ - row-invariance unit tests (per kernel and per layer), the exact test, gates
- KILL-LOG.md - failed attempts
- Results go to ../BENCHMARK-LOG.md and ~/research/TRACKER.md with real times.

## Result (2026-12-12 20:18)

Final build: spark-ergo-run `batch-invariant` @ a39c146 (patches/0001-0011), image `spark-ergo-exl3:bi-a39c146`,
config "bi11" (env in rounds/R2.md and ../BENCHMARK-LOG.md, 12-12 13:38-20:18 entry). Run scripts:
../spark-ergo/launch/rendered/variants/run-rN-bi11.sh and run-rN-nodraft-bi11.sh (mode file bi11 / nodraft-bi11).

- Exact at the configured maximum (max_num_seqs 8; a decode step of 8 requests / 64 tokens was formed), drafts on and
  off: exact_diag x2, api_gates exact, exact_max 42/42 (token ids + logprob bits), exact_long PASS; drafts on == off.
- KL vs shipped (held-out, top 20): mean 0.0176, top-1 92.7 %, ppl 6.3718 -> 6.3713.
- Cost without drafts: -3 to -6 % at 1 stream, -5 to -10 % at 4 streams; prefill unchanged.
- Tools: tools/row_invariance.py (kernels), tools/sched_test.py (scheduler), tools/exact_max.py, exact_long.py,
  kl_api.py (live), tools/pieces*.sh / final-gate.sh (jobs), build/ (image).
- Patch 1 (dense GEMV slices) is superseded and off in bi11; BI_ROUTER=1 (persistent matmul) is superseded by =2.
