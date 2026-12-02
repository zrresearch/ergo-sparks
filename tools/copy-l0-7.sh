#!/bin/bash
# Copy the Ergo-mxfp8 shards holding layers 0-7 (+ embeddings, final norm, LM head; shards 1-9 of 65) and the small
# files from the library on storage to spark-pny1:~/models/ergo-mxfp8-l0-7, then check each shard's sha256 against its
# library blob name. Goes over storage's 1G campus link while the storage link is down.
set -euo pipefail
SNAP=/mnt/tank/models/Amazon/hub/models--Amazon-FMR--Ergo-mxfp8/snapshots/badd2eca7a6b08fac13d11766c3b207084f7737c
DEST=models/ergo-mxfp8-l0-7
FILES="LICENSE.md README.md chat_template.jinja config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer.model tokenizer_config.json"
for i in 01 02 03 04 05 06 07 08 09; do FILES="$FILES model-000$i-of-00065.safetensors"; done
ssh user@spark-pny1 "mkdir -p $DEST"
ssh user@storage "cd $SNAP && tar -chf - $FILES" | ssh user@spark-pny1 "tar -C $DEST -xf -"
echo "copied; verifying"
ssh user@storage "cd $SNAP && for f in model-0000*-of-00065.safetensors; do echo \"\$(basename \$(readlink \$f))  \$f\"; done" \
  | ssh user@spark-pny1 "cd $DEST && sha256sum -c -"
echo "COPY-L0-7 DONE"
