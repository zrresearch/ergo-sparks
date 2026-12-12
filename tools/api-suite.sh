#!/bin/bash
# Playbook speed suite + API gates against one OpenAI-compatible Ergo server (stdlib client tools/api_gates.py, run on
# this host). Writes each part's output to logs/suite/<TAG>-<part>.txt and prints them.
#   api-suite.sh TAG URL [LONG_TOKENS] [API_KEY]
#   LONG_TOKENS: the "target context" prompt for prefill, decode-after-long-prompt and the needle (default 170000)
#   API_KEY_FILE=path: read the key from a file instead (keeps it off the command line)
#   NEEDLE_LEGACY=1: the old random-word needle (reproduces suites run before 2026-12-11)
set -uo pipefail
TAG=$1; URL=$2; LONG=${3:-170000}; KEY=${4:-}
G="python3 ~/research/ergo-sparks/tools/api_gates.py"; K="${KEY:+--api-key $KEY} ${API_KEY_FILE:+--api-key-file $API_KEY_FILE}"
O=~/research/ergo-sparks/logs/suite; mkdir -p $O
run() { local part=$1; shift; echo "=== $(date '+%F %T') $TAG $part: $*"; $G "$@" --url $URL $K > $O/$TAG-$part.txt 2>&1; echo "rc=$?" >> $O/$TAG-$part.txt; cat $O/$TAG-$part.txt; }
run bench bench --streams 1,2,4 --temps 0,0.7 --tokens 256 --reps 3 --prefill 2048,8192,32768,$LONG
run longdecode32k longdecode --size 32768 --tokens 256 --reps 3
run longdecodeT longdecode --size $LONG --tokens 256 --reps 1
run exact exact
run reuse reuse --size 30000 --turns 4
if [ "${NEEDLE_LEGACY:-0}" = 1 ]; then run needle needle --legacy-needle --size $LONG --depth 0.5   # pre-2026-12-11 form
else run needle needle --size $((LONG * 8 / 10)) --depth 0.5; fi   # prose needle, same prompt size as the old filler
echo "SUITE DONE $(date '+%F %T') $TAG"
