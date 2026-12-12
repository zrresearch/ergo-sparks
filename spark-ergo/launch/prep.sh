#!/bin/bash
# spark-ergo prep that is light enough to run while another model serves on the Dells (no GPU, little RAM):
#  1. the pinned source (spark-ergo e3ccaf8 + review conditions 1-2, branch fabsw1-contained d7f8397) to spark-dell1 ~/spark-ergo-src
#  2. the DSpark drafter HawkBearPig/Ergo-dspark-EXL3-4bit @cd22e072 from the library to ~/spark-ergo/dspark-exl3-4bit on
#     all 4 Dells, checked against its SHA256SUMS
#  3. the pinned base image docker.io/vllm/vllm-openai@sha256:76fa1e0c... pulled on spark-dell1 (df guard >= 150 GB free)
#  4. spark-dell1: ~/spark-ergo/mia-src = hard links to the verified Mia 2.50 pack (no extra space), so the shard container
#     can hard-link the dense files instead of copying them
set -uo pipefail
R=~/research/ergo-sparks/third_party/spark-ergo-run
DR=/srv/models/Amazon/hub/models--HawkBearPig--Ergo-dspark-EXL3-4bit/snapshots/cd22e0722976169c3c385b444aa6397f536988d1
BASE=docker.io/vllm/vllm-openai@sha256:76fa1e0c83d260a2c2590af53b7a699037bc1f7c2bbcc34f12a6707aabad16bc
echo "== $(date +%T) 1. source -> spark-dell1 ($(git -C $R rev-parse --short HEAD))"
rsync -a --delete --exclude .git $R/ spark-dell1:spark-ergo-src/ && ssh spark-dell1 "echo $(git -C $R rev-parse HEAD) > spark-ergo-src/.commit; grep -c b01f350d spark-ergo-src/docker/Dockerfile"
echo "== $(date +%T) 2. drafter"
for h in spark-max spark-dell1 spark-dell2 spark-dell3; do
  ( ssh $h 'mkdir -p spark-ergo/dspark-exl3-4bit spark-ergo-cache/home' && rsync -aL $DR/ $h:spark-ergo/dspark-exl3-4bit/ \
    && r=$(ssh $h 'cd spark-ergo/dspark-exl3-4bit && sha256sum -c --quiet SHA256SUMS 2>&1 | tail -2; echo rc=${PIPESTATUS[0]}') \
    && [ "$r" = rc=0 ] && echo "DRAFTER OK $h ($(grep -c . $DR/SHA256SUMS) files)" || echo "DRAFTER FAILED $h: $r" ) &
done; wait
echo "== $(date +%T) 3. base image pull on spark-dell1"
free=$(ssh spark-dell1 "df -BG --output=avail / | tail -1 | tr -dc 0-9")
if [ "$free" -ge 150 ]; then ssh spark-dell1 "docker pull -q $BASE && docker image inspect $BASE --format '{{.Id}} {{.Size}}'"; else echo "PULL SKIPPED: spark-dell1 free ${free}G < 150G"; fi
echo "== $(date +%T) 4. hard-linked Mia source on spark-dell1"
ssh spark-dell1 'S=.cache/huggingface/hub/models--Mia-AiLab--Ergo-1.1T-EXL3-4x-DGX-Sparks/snapshots/0e4091a28801dc0104575e5977dc5f2c6e43b809
  test -e spark-ergo/mia-src || { cp -rlL $S spark-ergo/mia-src.tmp && mv spark-ergo/mia-src.tmp spark-ergo/mia-src; }
  echo "mia-src files $(find spark-ergo/mia-src -type f | wc -l), links on dense-00001: $(stat -c %h spark-ergo/mia-src/model-dense-00001-of-00011.safetensors)"; df -BG --output=avail / | tail -1'
echo "PREP DONE $(date +%T)"
