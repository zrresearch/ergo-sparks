#!/bin/bash
# Tests on one dgpp boot once it serves: wait for /health 200 (max 60 min), a greedy coherence probe, then
#   exact (EXACT=1): tools/api_gates.py exact -> logs/suite/<TAG>-exact.txt (serial and concurrent shas)
#   needle sweep: tools/needle-sweep.sh <TAG> URL [SIZES]
#   dgpp-plain-tests.sh TAG [SIZES]
set -uo pipefail
TAG=$1; SIZES=${2:-}; URL=http://10.0.0.11:18080; E=~/research/ergo-sparks; O=$E/logs/suite; mkdir -p $O
for i in $(seq 360); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && break; sleep 10; done
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] || { echo "NOT SERVING after 60 min"; echo "PLAIN-TESTS DONE $(date '+%F %T') $TAG rc=2"; exit 2; }
echo "=== $(date '+%F %T') $TAG serving"
if [ "${EXACT:-1}" = 1 ]; then
  echo "=== $(date '+%F %T') $TAG exact"
  python3 $E/tools/api_gates.py exact --url $URL > $O/$TAG-exact.txt 2>&1; echo "rc=$?" >> $O/$TAG-exact.txt; cat $O/$TAG-exact.txt
fi
$E/tools/needle-sweep.sh $TAG $URL $SIZES
echo "PLAIN-TESTS DONE $(date '+%F %T') $TAG"
