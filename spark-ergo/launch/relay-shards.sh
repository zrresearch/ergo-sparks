#!/bin/bash
# Rank shards from spark-dell1 to spark-dell3 (rank 2) and spark-dell2 (rank 3), relayed through spark-max over fabsw1 (spark-dell1
# cannot ssh to the other Dells; spark-max reaches all three). tar stream, then sha256 -c on the target against the
# manifest made on spark-dell1. Free-space guard: target needs >= 160 GB before. Prints RELAY OK / RELAY FAILED.
set -uo pipefail
SH=spark-ergo/sharded/ergo-mia-exl3-2.50bpw-tp4
for p in "2 10.0.9.12 spark-dell3" "3 10.0.9.13 spark-dell2"; do set -- $p
  ( f=$(ssh $3 "df -BG --output=avail / | tail -1 | tr -dc 0-9"); [ "$f" -ge 160 ] || { echo "RELAY FAILED rank $1 -> $3: free ${f}G"; exit 1; }
    ssh -o BatchMode=yes spark-max "ssh -o BatchMode=yes 10.0.9.11 'tar -C $SH -cf - rank-$1 rank-$1.sha256' | ssh -o BatchMode=yes $2 'mkdir -p $SH && tar -C $SH -xf -'" || { echo "RELAY FAILED rank $1 -> $3: copy"; exit 1; }
    r=$(ssh $3 "cd $SH/rank-$1 && sha256sum -c --quiet ../rank-$1.sha256 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}")
    [ "$r" = rc=0 ] && echo "$(date +%T) RELAY OK rank $1 -> $3 ($(ssh $3 "wc -l < $SH/rank-$1.sha256") files)" || echo "$(date +%T) RELAY FAILED rank $1 -> $3: $r" ) &
done; wait; echo "RELAY DONE $(date +%T)"
