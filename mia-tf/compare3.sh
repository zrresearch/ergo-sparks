#!/bin/bash
# Boot one stack through its SparkMan launcher, run suite.sh parts, stop; repeat per argument.
#   compare.sh STACK:MODE:PARTS ...   STACK = mia | se (spark-ergo); MODE = mode-file value ("-" = default)
#   e.g. se:bi11:bench,prefill,exact,needle  mia:-:bench,prefill,exact,needle  se:-:bench,prefill
set -uo pipefail
T=~/research/ergo-sparks/tools; M=~/research/ergo-sparks/mia-tf; L=$M/logs; mkdir -p $L
URL0=http://10.0.0.11:8000
declare -A LN=([mia]=ln-mxm23i1l-f8e508 [se]=ln-mxk88k7y-6c17e8 [dg]=ln-mximnxog-ef27de) DIR=([mia]=mia-ergo [se]=spark-ergo [dg]=ergo-dgpp) KEY=([mia]=~/.config/mia-ergo/api-key.env [se]=~/.config/spark-ergo/api-key.env [dg]=none)
# dg = dgpp (HawkBearPig, its own HBP 3.08 pack; no API key; mode "-" = drafts on: current.knobs emptied for the run, restored after)
W=(spark-max spark-dell1 spark-dell3 spark-dell2); declare -A N
nconts() { local n=0; for r in 0 1 2 3; do n=$((n + $(ssh ${W[$r]} "docker ps -aq --filter name=ergo-spark --filter name=spark-ergo-r | wc -l"))); done; echo $n; }
stopall() { $T/sm-launcher.sh stop ${LN[mia]} >/dev/null; $T/sm-launcher.sh stop ${LN[se]} >/dev/null; $T/sm-launcher.sh stop ${LN[dg]} >/dev/null
  for i in $(seq 60); do [ "$(nconts)" = 0 ] && { sleep 15; return 0; }; sleep 5; done; echo "WARN containers still present"; }
for spec in "$@"; do
  IFS=: read -r st mode parts <<< "$spec"; key=$st-$mode; N[$key]=$(( ${N[$key]:-0} + 1 )); tag=${RUN:-r}-$st-${mode/-/default}-${N[$key]}
  echo "===== $(date +%T) $tag ($parts)"
  stopall
  URL=$URL0; [ $st = dg ] && URL=http://10.0.0.11:18080
  if [ $st = dg ]; then ssh spark-max "cp -n ~/ergo-dgpp/current.knobs ~/ergo-dgpp/current.knobs.pre-compare 2>/dev/null; : > ~/ergo-dgpp/current.knobs"
  elif [ "$mode" = - ]; then ssh spark-max "rm -f ~/${DIR[$st]}/mode"; else ssh spark-max "echo $mode > ~/${DIR[$st]}/mode"; fi
  $T/sm-launcher.sh start ${LN[$st]} >/dev/null; t0=$(date +%s); ok=0; sleep 30
  while [ $(( $(date +%s) - t0 )) -lt 2700 ]; do
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && { ok=1; break; }
    if [ $st != dg ] && [ $(( $(date +%s) - t0 )) -gt 90 ] && [ "$(nconts)" -lt 4 ]; then echo "BOOT FAILED $tag: $(nconts) containers"; ssh spark-max "tail -30 ~/.cache/sparkman/launch/${LN[$st]}.log" | cut -c1-300; break; fi
    sleep 10
  done
  [ $ok = 1 ] && echo "$(date +%T) healthy after $(( $(date +%s) - t0 )) s" && DRAFT_FIELD=$([ $st = mia ] && echo draft) $M/suite2.sh $tag $URL ${KEY[$st]} $parts
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] || echo "SERVER DOWN before stop ($tag)"
  for r in 0 1 2 3; do ssh ${W[$r]} "c=\$(docker ps -q --filter name=ergo-spark --filter name=spark-ergo-r | head -1); [ -n \"\$c\" ] && docker logs --timestamps \$c > /tmp/$tag-r$r.log 2>&1"; scp -q ${W[$r]}:/tmp/$tag-r$r.log $L/ 2>/dev/null; ssh ${W[$r]} "rm -f /tmp/$tag-r$r.log"; done
  stopall; echo "$(date +%T) $tag stopped"
  [ $st = dg ] && ssh spark-max "[ -f ~/ergo-dgpp/current.knobs.pre-compare ] && mv ~/ergo-dgpp/current.knobs.pre-compare ~/ergo-dgpp/current.knobs"
done
ssh spark-max 'rm -f ~/mia-ergo/mode ~/spark-ergo/mode'; echo "COMPARE DONE $(date +%T)"
