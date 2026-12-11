#!/bin/bash
# Operator 2026-12-10: before freeing spark-max for the Ergo packs, sha256 EVERY file of each model copy on spark-max and of
# the library copy on storage (both hashed in full, following symlinks), compare by relative path.
# Result per item: FULL MATCH (every max file has an identical library file) or KEEP (with the reason).
# Deletes nothing. Manifests: ergo-sparks/logs/maxverify/<item>.{max,tank}.sha256
set -uo pipefail
L=~/research/ergo-sparks/logs/maxverify; mkdir -p $L
T=user@10.0.1.5; TM=/mnt/tank/models; MH=/home/user
ITEMS=(
 "inkling2small|$MH/models/Inkling-2-Small-NVFP4|$TM/ThinkingMachines/hub/models--thinkingmachines--Inkling-2-Small/snapshots/e242a97e271095c11bc33ddb3850d37e22917343"
 "bolt-v1|$MH/models/Bolt-74B-lsb-nvfp4-v1|$TM/Nemotron/zrresearch-Bolt-74B-lsb-nvfp4-v1"
 "bolt-v2|$MH/models/Bolt-74B-lsb-v2|$TM/Nemotron/zrresearch-Bolt-74B-lsb-v2"
 "ripple-ajensenwaud|$MH/models/Ripple-65B-Preview-exl3-5.0bpw-ajensenwaud|$TM/Ricursive/hub/models--ajensenwaud--Ripple-65B-Preview-exl3-5.0bpw/snapshots/1d260f752b753d2b17571de237029b5e2251db07"
 "apex-exl3-4bpw|$MH/.cache/huggingface/hub/models--local--apex-flash-1-EXL3-4bpw-mcg/snapshots/local-20261108|$TM/GLM/local/apex-flash-1-EXL3-4bpw-mcg"
 "qwen38-27b|$MH/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0|$TM/Qwen/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
)
HASH='cd "$0" && find -L . -type f -print0 | xargs -0 -r -P6 -n4 sha256sum | sed "s#  \./#  #" | sort -k2'
for it in "${ITEMS[@]}"; do
  IFS='|' read -r name mp tp <<<"$it"
  echo "$(date +%H:%M:%S) $name: hashing"
  ssh -o BatchMode=yes spark-max "bash -c '$HASH' '$mp'" > $L/$name.max.sha256 2>$L/$name.max.err &
  ssh -o BatchMode=yes $T "bash -c '$HASH' '$tp'" > $L/$name.tank.sha256 2>$L/$name.tank.err &
  wait
  nm=$(wc -l < $L/$name.max.sha256); nt=$(wc -l < $L/$name.tank.sha256)
  missing=$(join -1 2 -2 2 -v 1 <(sort -k2 $L/$name.max.sha256) <(sort -k2 $L/$name.tank.sha256) | wc -l)
  differ=$(join -1 2 -2 2 <(sort -k2 $L/$name.max.sha256) <(sort -k2 $L/$name.tank.sha256) | awk '$2!=$3' | wc -l)
  errs=$(cat $L/$name.max.err $L/$name.tank.err | wc -l)
  if [ "$nm" -gt 0 ] && [ "$missing" = 0 ] && [ "$differ" = 0 ] && [ "$errs" = 0 ]; then
    echo "$(date +%H:%M:%S) $name: FULL MATCH (max $nm files, tank $nt files)"
  else
    echo "$(date +%H:%M:%S) $name: KEEP (max $nm files, tank $nt; not in tank $missing, differ $differ, errors $errs)"
    join -1 2 -2 2 -v 1 <(sort -k2 $L/$name.max.sha256) <(sort -k2 $L/$name.tank.sha256) | head -5 | sed 's/^/   not in tank: /'
  fi
done
echo "VERIFY DONE $(date +%H:%M:%S)"
