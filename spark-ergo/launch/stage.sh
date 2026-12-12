#!/bin/bash
# spark-ergo heavy staging, run only while the Dells are otherwise idle. Each step checks before it moves on; prints
# STAGE-SE DONE or STAGE-SE FAILED <step>. Never deletes model data.
#  a. spark-dell1: re-check the Mia 2.50 source (hard links in ~/spark-ergo/mia-src) against the library blob sha256s
#  b. spark-dell1: docker build spark-ergo-exl3:d7f8397 from ~/spark-ergo-src (pinned base digest, exllamav3 @10593655,
#     sparknet @b01f350d)
#  c. spark-dell1: TP4 shards, rank 0..3, in the image as user (--user), dense files hard-linked; sha256 manifest per rank
#  d. shards to their ranks over fabsw1: rank 0 spark-max, rank 2 spark-dell3, rank 3 spark-dell2; sha256 -c on each target
#  e. image spark-dell1 -> spark-max, spark-dell3, spark-dell2: one docker save | docker load at a time (flock, df guards, a watcher
#     stops the save by PID if spark-dell1 drops under 30 GB; checks no save is left running)
#  f. page cache of the copied files dropped with posix_fadvise (no root needed)
set -uo pipefail
exec 9>~/research/ergo-sparks/logs/.spark-ergo-stage.lock; flock -n 9 || { echo "another stage.sh holds the lock"; exit 1; }
IMG=spark-ergo-exl3:d7f8397; SH=spark-ergo/sharded/ergo-mia-exl3-2.50bpw-tp4
LIB=/srv/models/MiaAI/hub/models--Mia-AiLab--Ergo-1.1T-EXL3-4x-DGX-Sparks/snapshots/0e4091a28801dc0104575e5977dc5f2c6e43b809
fail() { echo "STAGE-SE FAILED $1 $(date +%T)"; exit 1; }
free() { ssh -o BatchMode=yes $1 "df -BG --output=avail / | tail -1 | tr -dc 0-9"; }
step() { echo; echo "== $(date +%T) $*"; }
STEPS=${STEPS:-abcdef}

if [[ $STEPS == *a* ]]; then step "a. Mia source check on spark-dell1"
want=$(cd $LIB && for f in $(find . -type l -o -type f | sed 's#^\./##'); do b=$(basename "$(readlink $f)"); [[ ${#b} = 64 ]] && echo "$b  $f"; done)
r=$(echo "$want" | ssh spark-dell1 "cd spark-ergo/mia-src && sha256sum -c --quiet - 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}")
[ "$r" = rc=0 ] && echo "MIA SRC OK ($(echo "$want" | grep -c .) files vs library blob sha256)" || fail "a: $r"
fi

if [[ $STEPS == *b* ]]; then step "b. image build on spark-dell1"
[ "$(free spark-dell1)" -ge 120 ] || fail "b: spark-dell1 free $(free spark-dell1)G < 120G"
ssh spark-dell1 "cd spark-ergo-src && docker build -f docker/Dockerfile -t $IMG . > ~/spark-ergo/build-d7f8397.log 2>&1; rc=\$?; tail -5 ~/spark-ergo/build-d7f8397.log; exit \$rc" || fail "b: docker build (log spark-dell1 ~/spark-ergo/build-d7f8397.log)"
ssh spark-dell1 "docker image inspect $IMG --format '{{.Id}} {{.Size}}'; grep -m1 'sparknet proxy ABI' ~/spark-ergo/build-d7f8397.log"
fi

if [[ $STEPS == *c* ]]; then step "c. TP4 shards on spark-dell1"
for r in 0 1 2 3; do
  [ "$(free spark-dell1)" -ge 110 ] || fail "c: spark-dell1 free $(free spark-dell1)G < 110G before rank $r"
  ssh spark-dell1 "test -f $SH/rank-$r/spark_ergo_tp_shard.json && echo 'rank $r already sharded' || docker run --rm --user \$(id -u):\$(id -g) -e HOME=/tmp --entrypoint python3 -v \$HOME/spark-ergo:/w $IMG scripts/shard_ergo_tp4.py --src /w/mia-src --dst /w/sharded/ergo-mia-exl3-2.50bpw-tp4/rank-$r --rank $r --tp-size 4 2>&1 | tail -2" || fail "c: rank $r"
  ssh spark-dell1 "cd $SH/rank-$r && find . -type f | sort | xargs -P 8 -n 4 sha256sum | sort -k2 > ../rank-$r.sha256 && echo rank $r: \$(wc -l < ../rank-$r.sha256) files \$(du -sbL . | cut -f1) B"
done
fi

if [[ $STEPS == *d* ]]; then step "d. shards to their ranks"
for p in "0 10.0.9.10 spark-max" "2 10.0.9.12 spark-dell3" "3 10.0.9.13 spark-dell2"; do set -- $p
  ( [ "$(free $3)" -ge 160 ] || { echo "SHARD COPY FAILED $3: free $(free $3)G < 160G"; exit 1; }
    ssh spark-dell1 "ssh -o BatchMode=yes $2 'mkdir -p $SH' && rsync -a $SH/rank-$1 $SH/rank-$1.sha256 $2:$SH/" \
    && r=$(ssh $3 "cd $SH/rank-$1 && sha256sum -c --quiet ../rank-$1.sha256 2>&1 | tail -3; echo rc=\${PIPESTATUS[0]}") \
    && [ "$r" = rc=0 ] && echo "SHARD OK rank $1 -> $3 ($(ssh $3 "wc -l < $SH/rank-$1.sha256") files)" || echo "SHARD COPY FAILED rank $1 -> $3: ${r:-copy}" ) &
done; wait
fi

if [[ $STEPS == *e* ]]; then step "e. image to spark-max, spark-dell3, spark-dell2"
for h in spark-max spark-dell3 spark-dell2; do
  if ssh $h "docker image inspect $IMG >/dev/null 2>&1"; then echo "$h has $IMG"; continue; fi
  fs=$(free spark-dell1); fd=$(free $h); [ "$fs" -ge 60 ] && [ "$fd" -ge 80 ] || fail "e: free spark-dell1 ${fs}G $h ${fd}G"
  echo "$(date +%T) $IMG spark-dell1 -> $h"
  ssh spark-dell1 "docker save $IMG & p=\$!; ( while kill -0 \$p 2>/dev/null; do a=\$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ \$a -lt 30 ] && { echo DF-ABORT \$a >&2; kill \$p; }; sleep 5; done ) & wait \$p" | ssh $h 'docker load' || fail "e: save/load to $h"
done
for h in spark-dell1 spark-max spark-dell3 spark-dell2; do echo "$h $(ssh $h "docker image inspect $IMG --format '{{json .RootFS.Layers}}' | sha256sum | cut -c1-12; pgrep -fa '[d]ocker save' | head -2")"; done
fi

if [[ $STEPS == *f* ]]; then step "f. drop page cache of staged files"
for h in spark-max spark-dell1 spark-dell2 spark-dell3; do ssh $h "python3 - <<'P'
import os, glob
n = 0
for pat in ['spark-ergo/**/*.safetensors', 'models/Inkling-2-Small-NVFP4/*.safetensors', '.cache/huggingface/hub/models--Mia-AiLab--Ergo-1.1T-EXL3-4x-DGX-Sparks/blobs/*']:
    for f in glob.glob(os.path.expanduser('~/' + pat), recursive=True):
        try:
            fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
        except OSError: pass
print(os.uname().nodename, 'fadvised', n, 'files')
P
free -g | sed -n 2p"; done
fi
echo "STAGE-SE DONE $(date +%T)"
