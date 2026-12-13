# spark-ergo batch-invariant decode (operator go 2026-12-12 ~14:10)

Goal: greedy output of a request is the same bits whether it runs alone or beside other requests (spark-ergo
e3ccaf8 + review conditions, Mia 2.50 TP4 on the 4 Dells), with the cost of each piece measured.
Bar: the exact test (serial x2, 2 and 5 concurrent, identical and distinct prompts, drafts on and off) 5/5 equal.

- rounds/R1.md - map of batch-dependent paths, unit test design and results on the current code
- patches/NNNN-*.patch - one change each, behind a flag (default off)
- tools/ - row-invariance unit tests (per kernel and per layer), the exact test, gates
- KILL-LOG.md - failed attempts
- Results go to ../BENCHMARK-LOG.md and ~/research/TRACKER.md with real times.
