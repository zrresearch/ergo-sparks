# Kill log: spark-ergo batch-invariant decode

Every idea or attempt that failed its gate: date and time, code, numbers, what the variant was.

## 2026-12-12 14:22 - BI dense via 16-row GEMV slices (SPARK_ERGO_BI_DENSE_GEMV_ROWS=64, commit 05389ff) - superseded
- Exact: it works (part of bix, gate PASS 14:21). Speed: killed on the kernel screen (row_invariance.py dense_time,
  spark-dell1, image bi-1462d19, median of 50 warm calls): each 16-row pass re-reads the weights, so wqkv at 32 rows is
  150 us vs 61 us served (CUTLASS W8A8) and 52 us for CUTLASS at every M; wo/shared at 64 rows 227-259 us vs 42-46 us.
- Replacement: CUTLASS W8A8 for every M (env SPARK_ERGO_SM121_FP8_GEMV_MAX_M=0), already row-invariant for M 1..64
  (unit test PASS, 5 shapes) and the fastest or within 4 us of the fastest at every M except wqkv at 1 row
  (52 vs 34 us). Flag kept in the series (default off) for the record.

## 2026-12-12 14:22 - BI LM head via INT8 GEMV in 16-row passes (env SPARK_ERGO_SM121_INT8_MM=0) - superseded
- Row-invariant (unit test PASS), but each 16-row pass re-reads the 512 MiB shard: 2.3 ms per pass, 4.5 ms at 24-32
  rows, 9.0 ms at 64 rows. Replaced by BI 7 (int8_mm_sm121 for every M <= 64: row-invariant, 2.43-2.56 ms flat).

## 2026-12-12 14:37 - pieces run 1 (image bi-6db6eda, config bi7) stopped after its first boot
- bi7-1 boot (healthy 14:26:43): speed bench completed (last item prefill 32K at ~14:36), then exact_diag, api_gates,
  kl_api and exact_long all got "connection refused": the server was down. The launcher stop removed the containers
  before the logs were read, so the cause is unknown. My process failure: pieces.sh did not keep container logs.
- Stopped the job by PID (14:37). Reproduction on the same image: nodraft-bi7 boot ran exact_diag clean (14:39-14:42);
  a fresh bi7 boot with log followers ran one 32K prefill, then the same full bench (14:46-14:52), then exact_diag x2,
  api_gates exact, kl_api and exact_long (14:52-14:58): no crash, health 200 throughout.
- pieces.sh now follows every rank's log into ~/spark-ergo/bi-logs/<tag>-rN.log on each node (kept after the stop)
  and reports SERVER DOWN before each stop.

## 2026-12-12 14:58-15:02 - pieces run 2 stopped at once
- The bi7 repro server from 14:43 (image bi-6db6eda) was still up; the launcher's start did not replace it, so the
  first health check passed after 1 s on the old image. Stopped the job by PID; pieces.sh now stops and checks that
  no container is left before every start, and waits 30 s before the first health check. (Also killed my own
  shell with a too-wide pgrep -f pattern while stopping it; no other process was touched.)

## 2026-12-12 18:14-18:19 - final gate boots nodraft-bi11 and base did not start (rank 0)
- The launcher log on spark-max: "Conflict. The container name /spark-ergo-r0 is already in use": the previous boot's
  rank-0 container took ~70 s to be destroyed after the stop (docker events: kill, die 137, destroy), and the job's
  stop check (docker ps -aq) already reported none. Both boots ran without rank 0 and were stopped.
- The bi11 boot before them (17:57-18:14) was complete and is unaffected.
- Fix in pieces3.sh: stop waits until docker inspect finds no rank container on any node, then 15 s. The no-draft
  bi11 gate and the no-draft piece costs rerun in one job; base was not rerun (base-1/base-2 at 16:29 and 17:39 are
  a bit-identical KL pair already).
