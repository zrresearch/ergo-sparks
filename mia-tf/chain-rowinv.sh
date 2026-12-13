#!/bin/bash
# x1 (exact on), then if PASS: leave-one-out per piece and a graphs-off run (compare ref_hash with x1).
R=~/research/ergo-sparks/mia-tf/rowinv-run.sh; L=~/research/ergo-sparks/mia-tf/logs
$R x1 1
grep -q 'rowinv: PASS' $L/rowinv-x1.log || { echo "CHAIN STOP: x1 did not pass"; exit 1; }
for p in p0 p1 p2 p3 p4a p4b p5; do $R loo-$p 1 $p; done
$R x1-nograph 1 "" nograph
echo "CHAIN DONE $(date +%T)"
for t in x0 x1 loo-p0 loo-p1 loo-p2 loo-p3 loo-p4a loo-p4b loo-p5 x1-nograph; do echo "$t: $(grep -E 'rowinv: (PASS|FAIL)' $L/rowinv-$t.log | sed 's/.*rowinv: //')"; done
