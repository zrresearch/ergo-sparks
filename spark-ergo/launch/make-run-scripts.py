#!/usr/bin/env python3
"""Turn `spark-ergo render --json` (profile tp4-ring-exl3-250, nodes.fabsw1.json) into one run-rN.sh per rank with the
security review's conditions applied (ergo-sparks/review-spark-ergo.md):
  3  rank 0 serves on spark-max's fleet LAN address only, with an API key read from a root-of-user 0600 env file
     (VLLM_API_KEY via --env-file, so the key is never on a command line)
  4  no host Hugging Face cache mount; HF_HUB_OFFLINE=1
  7  no --security-opt=seccomp=unconfined / label=disable (kept only if startup fails without them: ALLOW_SECOPT=1)
  -  no --restart policy (SparkMan's launcher starts and stops it)
  -  container runs as user (--user uid:gid, HOME=/cache/home) unless ROOT_IN_CONTAINER=1
  -  spark-dell1 runs NVIDIA DOCA userspace: its RoCE devices are mlx5_0..3, so NCCL_IB_HCA names them
    make-run-scripts.py RENDER.json OUTDIR LAN_HOST"""
import json, os, shlex, sys

render, out, lan = sys.argv[1], sys.argv[2], sys.argv[3]
allow_secopt = os.environ.get("ALLOW_SECOPT") == "1"
root_in = os.environ.get("ROOT_IN_CONTAINER") == "1"
nodraft = os.environ.get("NODRAFT") == "1"   # diagnosis variant: no DSpark drafter (no --speculative-config / --draft-kv-pool)
suffix = "-nodraft" if nodraft else ""
# diagnosis variants (12-12): VARIANT names the suffix; ADD_ENV="K=V;K=V" adds container env; PC_OFF=1 turns prefix caching off
variant = os.environ.get("VARIANT", "")
if variant: suffix += "-" + variant
add_env = [x for x in os.environ.get("ADD_ENV", "").split(";") if x]
pc_off = os.environ.get("PC_OFF") == "1"
add_args = os.environ.get("ADD_ARGS", "").split()   # extra engine flags appended at the end
os.makedirs(out, exist_ok=True)
for r in json.load(open(render)):
    a = list(r["argv"])
    i = a.index("--restart"); del a[i:i + 2]
    if not allow_secopt:
        a = [x for x in a if not x.startswith("--security-opt=")]
    i = a.index("$HOME/.cache/huggingface:~/.cache/huggingface:rw"); del a[i - 1:i + 1]
    img = a.index(r["image"])
    extra = ["-e", "HF_HUB_OFFLINE=1"]
    if not root_in:
        extra += ["--user", "__UIDGID__", "-e", "HOME=/cache/home"]
    if r["node"] == "spark-dell1":
        j = a.index(next(x for x in a if x.startswith("NCCL_IB_HCA=")))
        a[j] = "NCCL_IB_HCA==mlx5_0,mlx5_1,mlx5_2,mlx5_3"
    if r["rank"] == 0:
        extra += ["--env-file", "__KEYFILE__"]
        k = a.index("--host"); assert a[k + 1] == "0.0.0.0"; a[k + 1] = lan
    if nodraft:
        i = a.index("--speculative-config"); del a[i:i + 2]
        a = [x for x in a if x != "--draft-kv-pool"]
    if pc_off:
        a = ["--no-enable-prefix-caching" if x == "--enable-prefix-caching" else x for x in a]
        if "--prefix-cache-retention-interval" in a:
            i = a.index("--prefix-cache-retention-interval"); del a[i:i + 2]
    for kv in add_env:
        extra += ["-e", kv]
    if os.environ.get("IMAGE"):   # 12-12 batch-invariant builds: run another image with the same argv
        a[img] = os.environ["IMAGE"]
    a = a[:img] + extra + a[img:] + add_args
    body = " ".join(shlex.quote(x) for x in a)
    body = body.replace("'$HOME/", '"$HOME"/\'').replace("__UIDGID__", '"$(id -u):$(id -g)"').replace("__KEYFILE__", '"$HOME"/spark-ergo/api-key.env')
    open(f"{out}/run-r{r['rank']}{suffix}.sh", "w").write(
        "#!/bin/bash\n# spark-ergo rank %d on %s, rendered by spark-ergo render (tp4-ring-exl3-250) + make-run-scripts.py\nset -euo pipefail\n"
        "mkdir -p \"$HOME\"/spark-ergo-cache/home\ndocker rm -f spark-ergo-r%d >/dev/null 2>&1 || true\nexec %s\n" % (r["rank"], r["node"], r["rank"], body))
    print(r["rank"], r["node"], "ok")
