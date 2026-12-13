#!/usr/bin/env bash
# SparkMan launcher entry (head spark-max): Mia AI Lab's Ergo 1.1T TensorFold recipe (MiaAI-Lab/Ergo-1.1T-DGX-Sparks
# @c488d86, TensorFold ashhart @bf1a2eb2 + 55 patches, image tensorfold-ergo-spark:1e2251bf7376) on the 4 Dells (fabsw1).
# Same docker run as her start.sh (image, env, serve args), with the review conditions (mia-tf/review-mia-ergo.md):
# API on spark-max's fleet LAN address with a key (TENSORFOLD_API_KEY via --env-file), rendezvous/RoCE on CX-7 port 0
# (TCP on port 1 is firewalled), per-rank HCA names (spark-dell1 = mlx5_*), NFS volumes on spark-max's existing read-only
# export of ~/.cache/huggingface (no export changes), containers as user, HF offline, no downloads.
# Ranks: 0 spark-max, 1 spark-dell1 (.100.11), 2 spark-dell3 (.100.12), 3 spark-dell2 (.100.13).
# ~/mia-ergo/mode (optional): "nodraft" = no /dspark mount and --no-drafts; "fp8kv" = TF_ERGO_KV5=0.
set -euo pipefail
cd "$(dirname "$0")"
IMAGE=$(cat ~/mia-ergo/image 2>/dev/null || echo tensorfold-ergo-spark:1e2251bf7376); NAME=ergo-spark; MASTER=10.0.9.10; NPORT=29580; PORT=8000; LAN=10.0.0.11
W=(local 10.0.9.11 10.0.9.12 10.0.9.13)
HCA=(rocep1s0f0,roceP2p1s0f0 mlx5_0,mlx5_2 rocep1s0f0,roceP2p1s0f0 rocep1s0f0,roceP2p1s0f0)
SNAP=hub/models--Mia-AiLab--Ergo-1.1T-EXL3-v2-2.5bpw/snapshots/c4241de67ae8defaa3a88cac726ac816c8450620
DSNAP=hub/models--Amazon-FMR--Ergo-dspark/snapshots/dd6ea892381880c614a3b6167efb37ebd6dc781f
CONTEXT=${CONTEXT:-524288}; PARALLEL=${PARALLEL:-4}
M=$(cat ~/mia-ergo/mode 2>/dev/null || true); echo "mode: ${M:-default}"
KV5=1; DRAFT=1; [[ $M == *nodraft* ]] && DRAFT=0; [[ $M == *fp8kv* ]] && KV5=0
on() { if [[ $1 == local ]]; then bash -c "$2"; else ssh -n -o BatchMode=yes user@$1 "$2"; fi; }
for r in 0 1 2 3; do on ${W[$r]} "docker rm -f $NAME >/dev/null 2>&1 || true"; done
# NFS volumes (her prepare_nfs, on the existing fsid=0 export)
for r in 1 2 3; do on ${W[$r]} "docker volume inspect ergo-11t-exl3-25bpw-mul1 >/dev/null 2>&1 || docker volume create --driver local --opt type=nfs --opt o=addr=$MASTER,ro,nfsvers=4.2,rsize=1048576,wsize=1048576,nconnect=8,hard,timeo=600,retrans=2 --opt device=:/$SNAP ergo-11t-exl3-25bpw-mul1 >/dev/null; docker volume inspect ergo-dspark >/dev/null 2>&1 || docker volume create --driver local --opt type=nfs --opt o=addr=$MASTER,ro,nfsvers=4.2,rsize=1048576,wsize=1048576,nconnect=8,hard,timeo=600,retrans=2 --opt device=:/$DSNAP ergo-dspark >/dev/null"; done
# rank secret (her start.sh)
mkdir -p .state; [ -s .state/rank.secret ] || { head -c 32 /dev/urandom | base64 > .state/rank.secret; chmod 600 .state/rank.secret; }
for r in 1 2 3; do ssh -o BatchMode=yes user@${W[$r]} "umask 077 && cat > /tmp/ergo-spark-rank.secret && chmod 600 /tmp/ergo-spark-rank.secret" < .state/rank.secret; done
gid() { on $1 "python3 -c '
import glob,os,sys
h=sys.argv[1]; b=f\"/sys/class/infiniband/{h}/ports/1\"
for p in sorted(glob.glob(b+\"/gids/*\"),key=lambda s:int(os.path.basename(s))):
    i=os.path.basename(p); g=open(p).read().strip(); t=b+\"/gid_attrs/types/\"+i
    if os.path.exists(t) and \"RoCE v2\" in open(t).read() and g.startswith(\"0000:0000:0000:0000:0000:ffff:\"): print(i); break
' $2"; }
envs() { local r=$1 g=$2
  echo "-e HF_HUB_OFFLINE=1 -e TENSORFOLD_NO_UPDATE_CHECK=1 -e TENSORFOLD_NO_LIVE=1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_CACHE_PATH=/cache/nv -e TENSORFOLD_MEMORY_RESERVE_GIB=6.5 -e NCCL_COMM_ID=$MASTER:$NPORT -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e NCCL_IB_HCA=${HCA[$r]} -e NCCL_IB_GID_INDEX=$g -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4 -e TF_COMM_BACKEND=roce -e TF_TP_ROCE_FALLBACK=nccl -e TF_TP_ROCE_FAST=1 -e TF_TP_ROCE_CPU=19 -e TF_TP_MAILBOX_MAX_KB=1024 -e TF_TP_PLAN_PIN=auto -e TF_ERGO_DENSE_Q8=1 -e TENSORFOLD_PREFILL_SHARE=0.68 -e TF_ERGO_KV5=$KV5 -e TF_TP_PLAN_LINK=rdma -e TF_ERGO_ALLOC_SHARED_DRAFTS=0 -e TF_ERGO_DSPARK_ADAPTIVE_K_SAMP=1 -e TF_TP_ROCE_SINGLE_KB=32 -e NCCL_MAX_CTAS=2"; }
COMMON="--label tf.recipe=ergo-spark --gpus all --network host --ipc host --ulimit memlock=-1:-1 --device /dev/infiniband:/dev/infiniband"
SARGS="--tp 4 --master $MASTER --master-port $NPORT --rank-secret /run/rank.secret --context $CONTEXT --parallel $PARALLEL --kv-cache fp8 --no-update-check"
[ $DRAFT = 0 ] && SARGS="$SARGS --no-drafts"
mkdir -p ~/.cache/tensorfold-ergo/nv
# ~/mia-ergo/extra.env (optional): extra KEY=VALUE lines for every rank (e.g. TF_ERGO_EXACT=1), copied to the workers
XE=""; if [ -s ~/mia-ergo/extra.env ]; then XE="--env-file \$HOME/mia-ergo-extra.env"; cp ~/mia-ergo/extra.env ~/mia-ergo-extra.env
  for r in 1 2 3; do ssh -o BatchMode=yes user@${W[$r]} "cat > ~/mia-ergo-extra.env" < ~/mia-ergo/extra.env; done; echo "extra env: $(cut -d= -f1 ~/mia-ergo/extra.env | tr '\n' ' ')"; fi
echo "image: $IMAGE"
G0=$(gid local ${HCA[0]%%,*}); G0=${G0:-3}
DSM=""; [ $DRAFT = 1 ] && DSM="-v $HOME/.cache/huggingface/$DSNAP:/dspark:ro"
echo "rank 0: $(docker run -d --name $NAME --label tf.rank=0 $COMMON -u $(id -u):$(id -g) $(envs 0 $G0) --env-file $HOME/mia-ergo/api-key.env $(eval echo $XE) \
  -v $HOME/.cache/tensorfold-ergo/nv:/cache/nv -v $HOME/.cache/huggingface/$SNAP:/model:ro $DSM -v $HOME/mia-ergo/recipe/templates:/templates:ro \
  -v $PWD/.state/rank.secret:/run/rank.secret:ro $IMAGE /usr/local/bin/tensorfold-native serve /model --host $LAN --port $PORT --name Ergo-1.1T --rank 0 $SARGS \
  --chat-template /templates/ergo.jinja | cut -c1-12)"
for r in 1 2 3; do
  g=$(gid ${W[$r]} ${HCA[$r]%%,*}); g=${g:-3}; DV=""; [ $DRAFT = 1 ] && DV="-v ergo-dspark:/dspark:ro"
  echo "rank $r: $(on ${W[$r]} "mkdir -p \$HOME/.cache/tensorfold-ergo/nv && docker run -d --name $NAME --label tf.rank=$r $COMMON -u \$(id -u):\$(id -g) $(envs $r $g) $XE -v \$HOME/.cache/tensorfold-ergo/nv:/cache/nv -v ergo-11t-exl3-25bpw-mul1:/model:ro $DV -v /tmp/ergo-spark-rank.secret:/run/rank.secret:ro $IMAGE /usr/local/bin/tensorfold-native serve /model --rank $r $SARGS" | cut -c1-12) gid $g"
done
echo "started; waiting for /health"
for i in $(seq 1 240); do
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://$LAN:$PORT/health)" = 200 ] && { echo "HEALTHY after $((i*10)) s"; exit 0; }
  for r in 0 1 2 3; do s=$(on ${W[$r]} "docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null"); [ "$s" = running ] || { echo "rank $r container $s"; on ${W[$r]} "docker logs --tail 30 $NAME 2>&1"; exit 1; }; done
  sleep 10
done
echo "not healthy after 40 min"; exit 1
