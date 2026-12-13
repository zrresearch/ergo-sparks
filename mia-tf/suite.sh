#!/bin/bash
# One stack's measurement set for the Mia-vs-spark-ergo comparison (2026-12-13), against a running server.
#   suite.sh TAG URL KEYFILE PARTS     PARTS: any of bench,prefill,exact,needle (comma list)
# bench: x1/x2/x4 prose/code/count, T=0 and T=1.0 (+top_k 20 on every request: her sampling setting), 256 tokens, 3 reps
# prefill: cold (nonce) filler sizes 5120..327680 = ~4K/8K/33K/66K x2 reps, ~131K/262K x1 prompt tokens (her table); exact: exact_max.py text mode (+ "draft": false serial);
# needle: WikiText-103 train head haystack, ~500K-token prompt (her 512K per stream), depth 0.5, thinking off.
set -uo pipefail
TAG=$1; URL=$2; KEYF=$3; PARTS=${4:-bench,prefill,exact,needle}
T=~/research/ergo-sparks/tools; B=~/research/ergo-sparks/batch-invariant/tools; L=~/research/ergo-sparks/mia-tf/logs; mkdir -p $L
G="python3 $T/api_gates.py"
run() { local part=$1; shift; echo "=== $(date '+%F %T') $TAG $part"; "$@" > $L/$TAG-$part.txt 2>&1; echo "rc=$?" >> $L/$TAG-$part.txt; grep -E "decode|prefill|PASS|FAIL|found|equal|rc=|error|Error" $L/$TAG-$part.txt | head -60; }
[[ $PARTS == *bench* ]] && run bench $G bench --url $URL --api-key-file $KEYF --streams 1,2,4 --temps 0,1.0 --tokens 256 --reps 3 --prefill "" --extra '{"top_k": 20}'
[[ $PARTS == *prefill* ]] && { run prefillA $G bench --url $URL --api-key-file $KEYF --streams 1 --temps 0 --tokens 8 --reps 2 --prefill 5120,10240,40960,81920 --extra '{"top_k": 20}';
                              run prefillB $G bench --url $URL --api-key-file $KEYF --streams 1 --temps 0 --tokens 8 --reps 1 --prefill 163840,327680 --extra '{"top_k": 20}'; }
[[ $PARTS == *exact* ]] && run exact python3 $B/exact_max.py --url $URL --api-key-file $KEYF --tag $TAG --out $L --no-logprobs ${DRAFT_FIELD:+--draft-off-field $DRAFT_FIELD}
[[ $PARTS == *needle* ]] && run needle $G needle --url $URL --api-key-file $KEYF --size 500000 --depth 0.5 --haystack ~/research/ergo-sparks/reference/needle/wikitext103-train-head.txt --save $L/$TAG-needle.json
echo "SUITE DONE $TAG $(date '+%F %T')"
