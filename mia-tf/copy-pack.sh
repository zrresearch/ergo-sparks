#!/bin/bash
# Copy Mia's v2 pack from the library (manager /srv/models, read-only) to spark-max ~/.cache/huggingface (the NFS-exported
# cache) while the library download finishes: rsync -aL of the snapshot's completed files every few minutes, 150 MB/s
# cap (spark-max writeback; see 12-12 18:14), then a final pass and a sha256 check of every file against its library blob
# name (LFS sha256). Prints COPY DONE / COPY FAILED.
set -uo pipefail
SHA=c4241de67ae8defaa3a88cac726ac816c8450620
S=/srv/models/MiaAI/hub/models--Mia-AiLab--Ergo-1.1T-EXL3-v2-2.5bpw/snapshots/$SHA/
D=.cache/huggingface/hub/models--Mia-AiLab--Ergo-1.1T-EXL3-v2-2.5bpw/snapshots/$SHA/
ssh spark-max "mkdir -p ~/$D"
while true; do
  done_dl=$(ssh -o BatchMode=yes user@10.0.1.5 'grep -c "ALL DONE" /mnt/tank/models/logs/dl-ergo-mia-v2.log' < /dev/null)
  [ -d $S ] && rsync -aL --bwlimit=150000 --exclude '*.incomplete' $S spark-max:$D
  echo "$(date +%T) pass done; library done=$done_dl; spark-max files $(ssh spark-max "ls ~/$D | wc -l") $(ssh spark-max "du -sh ~/$D | cut -f1"); dirty $(ssh spark-max 'grep ^Dirty /proc/meminfo | tr -s " " | cut -d" " -f2') kB"
  [ "$done_dl" -ge 1 ] && break
  sleep 120
done
grep -q "FAILED" <(ssh -o BatchMode=yes user@10.0.1.5 'cat /mnt/tank/models/logs/dl-ergo-mia-v2.log' < /dev/null) && { echo "COPY FAILED: library download failed"; exit 1; }
rsync -aL --bwlimit=150000 $S spark-max:$D
# sha check: each LFS file's library blob name is its sha256
want=$(cd $S && for f in $(find . -type l | sed 's#^\./##'); do b=$(basename "$(readlink $f)"); [ ${#b} = 64 ] && echo "$b  $f"; done)
echo "checking $(echo "$want" | grep -c .) LFS files on spark-max"
r=$(echo "$want" | ssh spark-max "cd ~/$D && sha256sum -c --quiet - 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}")
echo "$r"; [ "$(echo "$r" | tail -1)" = rc=0 ] && echo "COPY DONE $(date +%T)" || echo "COPY FAILED sha $(date +%T)"
