#!/bin/bash
# Copy the whole Ergo-mxfp8 snapshot (76 files, 1.17 TB) from the library on storage to spark-dell2's HF cache, file by
# file through manager (no spark-dell2->storage key), skipping files already there at full size, then sha256-check every
# shard against its library blob name. Waits for the layers 0-7 copy to spark-pny1 to finish first (same 1G link).
set -euo pipefail
until grep -q "COPY-L0-7 DONE" ~/research/ergo-sparks/logs/copy-l0-7.log 2>/dev/null; do
  pgrep -f copy-l0-7.sh >/dev/null || { echo "layers 0-7 copy ended without DONE; not starting"; exit 1; }
  sleep 60
done
SHA=badd2eca7a6b08fac13d11766c3b207084f7737c
SNAP=/mnt/tank/models/Amazon/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/$SHA
DEST=.cache/huggingface/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/$SHA
ssh user@spark-dell2 "mkdir -p $DEST/assets"
ssh user@storage "cd $SNAP && find -L . -type f -printf '%s %P\n' | sort -k2" > /tmp/ergo-full-list.txt
echo "$(wc -l < /tmp/ergo-full-list.txt) files"
while read -r size f; do
  have=$(ssh -n user@spark-dell2 "stat -c %s '$DEST/$f' 2>/dev/null || echo 0")
  [ "$have" = "$size" ] && continue
  ssh -n user@storage "cd $SNAP && tar -chf - '$f'" | ssh user@spark-dell2 "tar -C $DEST -xf -"
  echo "$(date +%H:%M) $f"
done < /tmp/ergo-full-list.txt
echo "copied; verifying"
ssh user@storage "cd $SNAP && for f in model-*.safetensors; do echo \"\$(basename \$(readlink \$f))  \$f\"; done" \
  | ssh user@spark-dell2 "cd $DEST && sha256sum -c - | grep -v ': OK$' ; echo checked"
echo "COPY-FULL DONE"
