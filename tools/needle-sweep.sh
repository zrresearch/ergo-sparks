#!/bin/bash
# Needle at several context sizes and depths against one dgpp boot. Default (since 2026-12-11): the natural-prose
# needle of tools/api_gates.py (WikiText-2 haystack, SIZE = target prompt tokens measured on the server, reasoning
# off, graded on the reply's content). Replies saved to logs/suite/<TAG>-needle2-<size>-d<depth>.json.
#   needle-sweep.sh TAG URL [SPECS]     SPECS: size:depth list, default 24000:0.5,64000:0.5,100000:0.5,136000:0.5,136000:0.1,136000:0.9
# LEGACY=1 runs the pre-2026-12-11 sweep unchanged (random-word filler; SPECS = nominal filler sizes, tokens ~0.8x
# except 30000, which the old size default turned into 200000; each size in the suite form and low/1024 form).
set -uo pipefail
TAG=$1; URL=$2
G="python3 ~/research/ergo-sparks/tools/api_gates.py"
O=~/research/ergo-sparks/logs/suite; mkdir -p $O
if [ "${LEGACY:-0}" = 1 ]; then
  SIZES=${3:-30000,80000,100000,125000,170000}
  for s in ${SIZES//,/ }; do
    echo "=== $(date '+%F %T') $TAG needle nominal $s, suite form"
    $G needle --legacy-needle --url $URL --size $s --depth 0.5 --needle-tokens 64 --save $O/$TAG-needle-$s-suite.json; echo "rc=$?"
    echo "=== $(date '+%F %T') $TAG needle nominal $s, low/1024"
    $G needle --legacy-needle --url $URL --size $s --depth 0.5 --needle-tokens 1024 --reasoning-effort low --save $O/$TAG-needle-$s-low.json; echo "rc=$?"
  done
else
  SPECS=${3:-24000:0.5,64000:0.5,100000:0.5,136000:0.5,136000:0.1,136000:0.9}
  for sp in ${SPECS//,/ }; do
    s=${sp%%:*}; d=${sp##*:}
    echo "=== $(date '+%F %T') $TAG needle2 $s tokens depth $d, thinking off"
    $G needle --url $URL --size $s --depth $d --thinking off --save $O/$TAG-needle2-$s-d$d.json; echo "rc=$?"
  done
fi
echo "NEEDLE-SWEEP DONE $(date '+%F %T') $TAG"
