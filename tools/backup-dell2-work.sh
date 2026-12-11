#!/bin/bash
# Operator 2026-12-10: back up spark-dell2 ~/ergo/work (conversion work + checkpoint backup, 377 GiB, 78 files) to the
# storage library before freeing it. Copy as user (tar over ssh, relayed by this host: the Dells have no route to the
# storage net), then a sha256 manifest of every file on both sides; prints MANIFEST MATCH or MANIFEST MISMATCH.
# Deletes nothing.
set -uo pipefail
T=user@10.0.1.5; D=/mnt/tank/models/Amazon/ergo-convert-work-2026-12; L=~/research/ergo-sparks/logs
echo "start $(date -Is)"
ssh $T "mkdir -p $D && test -z \"\$(ls -A $D)\"" || { echo "FAILED: $D missing or not empty"; exit 1; }
ssh user@spark-dell2 'tar -C ~/ergo -cf - work' | ssh $T "tar -C $D -xf -"
rc=("${PIPESTATUS[@]}"); echo "copy done $(date -Is) rc ${rc[*]}"
[ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ] || { echo "FAILED copy"; exit 1; }
ssh user@spark-dell2 'cd ~/ergo && find work -type f -print0 | xargs -0 -P8 -n2 sha256sum | sort -k2' > $L/work-manifest-dell2.sha256 &
ssh $T "cd $D && find work -type f -print0 | xargs -0 -P8 -n2 sha256sum | sort -k2" > $L/work-manifest-tank.sha256 &
wait
n1=$(wc -l < $L/work-manifest-dell2.sha256); n2=$(wc -l < $L/work-manifest-tank.sha256)
echo "manifests $(date -Is): dell2 $n1 files, tank $n2 files"
scp -q $L/work-manifest-dell2.sha256 $L/work-manifest-tank.sha256 $T:$D/
if [ "$n1" -gt 0 ] && cmp -s $L/work-manifest-dell2.sha256 $L/work-manifest-tank.sha256; then
  echo "MANIFEST MATCH ($n1 files) $(date -Is)"
else
  echo "MANIFEST MISMATCH $(date -Is)"; diff $L/work-manifest-dell2.sha256 $L/work-manifest-tank.sha256 | head; exit 1
fi
