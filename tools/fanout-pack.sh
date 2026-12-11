#!/bin/bash
# Copy a staged, checked HF-cache repo from spark-dell1 to other Dells over the fabric (rsync as user, in parallel), then
# check every file on each target against the repo's SHA256SUMS. Prints FANOUT OK / FANOUT FAILED per target.
#   fanout-pack.sh REPO_DIR_NAME REV TARGET_FABRIC_IP...
set -uo pipefail
R=$1; V=$2; shift 2; D=.cache/huggingface/hub/$R
for ip in "$@"; do
  ( ssh user@spark-dell1 "ssh -o BatchMode=yes $ip 'mkdir -p $D/snapshots/$V $D/refs && printf %s $V > $D/refs/main' && rsync -a --partial $D/snapshots/$V/ $ip:$D/snapshots/$V/" \
      && r=$(ssh user@spark-dell1 "ssh -o BatchMode=yes $ip 'cd $D/snapshots/$V && sha256sum -c --quiet SHA256SUMS 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}'") \
      && [[ "$r" == "rc=0" ]] && echo "$(date +%H:%M:%S) FANOUT OK $ip (all SHA256SUMS entries match)" \
      || echo "$(date +%H:%M:%S) FANOUT FAILED $ip: ${r:-copy failed}" ) &
done
wait
echo "FANOUT DONE $(date +%H:%M:%S)"
