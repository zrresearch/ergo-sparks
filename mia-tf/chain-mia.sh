#!/bin/bash
# Start the Mia suite once the pack copy passed its sha check and the running compare job has finished.
L=~/research/ergo-sparks/mia-tf/logs
until grep -qE "COPY DONE|COPY FAILED" $L/copy-pack.log 2>/dev/null && grep -q "COMPARE DONE" $L/compare-run2.log; do sleep 20; done
grep -q "COPY FAILED" $L/copy-pack.log && { echo "copy failed; not starting"; exit 1; }
cd /projects/SparkMan && tmux new-window -d -t claude-jobs -n cmp-mia "cd /projects/SparkMan && pnpm -s job run --name 'Ergo compare: Mia TensorFold suite, then bi11 + shipped' -- bash -c 'RUN=b ~/research/ergo-sparks/mia-tf/compare2.sh mia:-:bench,prefill,exact,needle se:bi11:bench se:-:bench,prefill,exact mia:-:bench 2>&1 | tee $L/compare-run3.log'"
echo "started $(date +%T)"
