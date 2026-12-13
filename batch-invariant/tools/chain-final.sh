#!/bin/bash
# Start the BI10 final gate as soon as the pieces2 job prints PIECES DONE.
L=~/research/ergo-sparks/batch-invariant/logs/pieces2-run1.log
until grep -q "PIECES DONE" $L; do sleep 20; done
cd /projects/SparkMan && tmux new-window -d -t claude-jobs -n bi10-final "cd /projects/SparkMan && pnpm -s job run --name 'spark-ergo BI11 (a39c146) final gate' -- bash -c '~/research/ergo-sparks/batch-invariant/tools/final-gate.sh bi11 nodraft-bi11 base 2>&1 | tee ~/research/ergo-sparks/batch-invariant/logs/final-run1.log'"
echo "final gate started $(date +%T)"
