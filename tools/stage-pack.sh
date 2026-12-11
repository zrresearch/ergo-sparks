#!/bin/bash
# Copy a library pack (HF cache snapshot on storage, read-only at /srv/models on this host) to a node's HF cache as user,
# then check every file on the node against the pack's own SHA256SUMS (or, without one, against the library blob names
# = LFS sha256). Prints STAGE OK / STAGE FAILED per node. Never deletes anything.
#   stage-pack.sh FAMILY/hub/models--ORG--NAME REV HOST [HOST...]
set -uo pipefail
src=$1; rev=$2; shift 2
repo=$(basename "$src"); S=/srv/models/$src/snapshots/$rev
[ -d "$S" ] || { echo "no snapshot $S"; exit 1; }
for h in "$@"; do
  D=.cache/huggingface/hub/$repo
  echo "$(date +%H:%M:%S) $h: copy $(du -shL $S | cut -f1)"
  ssh user@$h "mkdir -p $D/snapshots/$rev $D/refs && printf %s $rev > $D/refs/main" || { echo "STAGE FAILED $h mkdir"; continue; }
  rsync -aL --partial --info=stats1 $S/ user@$h:$D/snapshots/$rev/ | grep -E "Total transferred|sent" | tail -1
  if [ -f $S/SHA256SUMS ]; then
    r=$(ssh user@$h "cd $D/snapshots/$rev && sha256sum -c --quiet SHA256SUMS 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}")
    n=$(grep -c . $S/SHA256SUMS)
  else
    want=$(cd $S && for f in $(find . -type l -o -type f | sed 's#^\./##'); do t=$(readlink $f); b=$(basename "$t"); [[ ${#b} = 64 ]] && echo "$b  $f"; done)
    n=$(echo "$want" | grep -c .)
    r=$(echo "$want" | ssh user@$h "cd $D/snapshots/$rev && sha256sum -c --quiet - 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}")
  fi
  if [[ "$r" == *"rc=0" && "$r" == "rc=0" ]]; then echo "$(date +%H:%M:%S) STAGE OK $h ($n files checked)"; else echo "$(date +%H:%M:%S) STAGE FAILED $h: $r"; fi
done
