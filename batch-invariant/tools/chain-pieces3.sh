#!/bin/bash
# After the BI10 final gate: no-draft piece costs (drafting acceptance does not confound kernel cost without drafts).
L=~/research/ergo-sparks/batch-invariant/logs/final-run1.log
until [ -f $L ] && grep -q "PIECES DONE" $L; do sleep 20; done
cd /projects/SparkMan && tmux new-window -d -t claude-jobs -n bi10-nd-pieces "cd /projects/SparkMan && pnpm -s job run --name 'spark-ergo BI11 no-draft piece costs' -- bash -c '~/research/ergo-sparks/batch-invariant/tools/pieces3.sh nodraft nodraft-bi11 nodraft-bi11-gemv8 nodraft-bi11-norouter nodraft-bi11-noattn nodraft-bi11-rs nodraft-bi11-nolmhead nodraft-bi11 nodraft 2>&1 | tee ~/research/ergo-sparks/batch-invariant/logs/pieces3-run1.log'"
echo "pieces3 started $(date +%T)"
