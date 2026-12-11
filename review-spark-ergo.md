# Security review: mjjjjaazing/spark-ergo @ e3ccaf8e

Reviewed 2026-12-10. Read-only: files, git metadata, GitHub API, Docker Hub API. Nothing from the repo or its upstreams was built, installed, imported or run. Upstreams (vcruz305/exllamav3, christopherowen/dgx-spark-networking) were cloned as bare data repos for diffing only.

## Verdict: PASS WITH CONDITIONS

No malicious code, no binaries, no telemetry and no phone-home found. The repo is Python, CUDA C++ source, JSON and three PNGs (checked: valid PNGs with nothing hidden). Its own build compiles every kernel from source with `nvcc`. The base image is the official `vllm/vllm-openai` arm64 image pinned by digest, and the ExLlamaV3 fork is built from source at a pinned commit (not from a prebuilt wheel). Against the dgpp bar (no binaries, one pinned FetchContent), it is close: one upstream is pinned by a movable tag, and one pip step fetches an unpinned build backend from PyPI. The real exposure is in the way it serves: the rendered `docker run` uses host networking, runs as root inside the container, binds the API to `0.0.0.0:8000` with no API key, mounts the host Hugging Face cache read-write, and turns off seccomp. None of these is a blocking finding.

**Conditions:**

1. **Pin sparknet to a commit.** `docker/Dockerfile:61-62` clones `--branch v0.6.0`, which is a tag that can be moved. Check out `b01f350d061a6434c2186df73fa568ab4a9e4aa0`, which is the commit the tag points to today (checked) and the one recorded in `upstreams.lock.json:57`. Also add `--no-build-isolation` to `Dockerfile:63`. Without it, pip downloads an unpinned `setuptools>=77` from PyPI into a temporary build environment.
2. **Build the ExLlamaV3 fork from source at the pinned commit, as the Dockerfile already does** (`Dockerfile:11-12,56-58`, commit `10593655…`). Do not use the fork's prebuilt wheels or its rolling `nightly` release, which its README advertises.
3. **Bind the API to our internal address and add an API key.** `spark_ergo/render.py:156` hardcodes `--host 0.0.0.0 --port 8000`, and the rendered args include no `--api-key`. With `--network=host` (`config/cluster.json:111`), port 8000 is open on every host interface. Edit the rendered argv. Limit 8000, 29500 (torch.distributed master, `render.py:84,270`) and vLLM's internal multi-node ports to the fleet subnet.
4. **Don't mount the host HF cache.** `render.py:334` mounts `$HOME/.cache/huggingface` read-write into the container as `~/.cache/huggingface`. If a token is stored there, the container can read it. The recommended profile serves from local paths (`/model`, `/dspark`), so drop that mount or point it at an empty directory, and set `HF_HUB_OFFLINE=1`.
5. **Use only the `tp4-ring-exl3-250` profile.** The `tp4-ring-dgpp-exl3-308-4k` profile (`config/cluster.json:419-439`, `render.py:198-213`) expects HawkBearPig's prebuilt dgpp release tarball (`upstreams.lock.json:80-86`). The TensorFold profile expects an image this repo does not build.
6. **Pass `--revision` to `hf download`.** README.md:110-111 downloads both models without a revision. The lock file has the revisions (`upstreams.lock.json:37-49`; the drafter's is a short hash).
7. **Try running without `--security-opt=seccomp=unconfined` and `--security-opt=label=disable`** (`config/cluster.json:119-120`). Keep them only if startup fails without them. `--device=/dev/infiniband`, `--cap-add=IPC_LOCK` and `memlock=-1` are what RDMA needs.
8. **Run the sharding container (README.md:115-122) with `--user $(id -u):$(id -g)`.** The image runs as root (`Dockerfile:23`), so without it the shard files are root-owned.

Not a security finding: the stack is built for a switchless ring (direct cables between neighbouring nodes, one /24 subnet per link, `config/nodes.example.json`; `SPARKNET_TRANSPORT=oneshot-ring4`). On our switch, the sparknet and RDMA prefill-ring settings will need changes before it can work.

---

## 1. Account and history

| Item | Finding | Citation |
|---|---|---|
| Account | `mjjjjaazing`, created 2025-01-13. 20 public repos, 2 followers. 13 of the 20 are forks, mostly LLM/agent tools and offensive-security tools (pentest/red-team harnesses, an abliteration tool). Original repos include a two-Spark DeepSeek cache patch and a Polymarket bot. Nothing malicious seen, but the account has little track record. | `gh api users/mjjjjaazing`, `/repos` |
| Repo | Created 2026-12-07 18:16 UTC. Now has 7 stars and 3 forks (it had none when first noted). No releases. One contributor. | `gh api repos/mjjjjaazing/spark-ergo` |
| Commits | 11 commits. Two author identities: the GitHub-linked one (initial commit, PRs #1-#3 squash-merged, three merge commits for #4-#6 committed by GitHub `web-flow`, which signs and verifies them) and an unlinked local-machine identity that wrote the four M23-M26 commits (unsigned). Both appear to be the same person. | `git log`; `gh api …/commits` |
| Rewritten history | None after publication. The initial commit's author time (12-07 12:43 UTC) is earlier than its committer time (16:37 UTC), so it was amended or rebased before the first push. After that, every push to `main` is a fast-forward (f207fcb -> 436d4fc -> afe448a -> 73cb08f -> merges). PR head SHAs in CI runs differ from the commits on main because PRs #1-#3 were squash-merged. Two blobs were dropped in history, and both are PNGs: `docs/ergo-deepswe-and-speed.png` was removed in 436d4fc, and older versions of two docs images were replaced. | `git rev-list --objects --all`; repo events API |
| Workflows | One workflow, `.github/workflows/ci.yml`. On push and PR it runs `./bin/spark-ergo validate/budget/shard-plan/doctor/render/cluster plan` (offline, with the example nodes file) and `python3 -m unittest`. It uses no secrets, has no `permissions:` block (the repo default applies), uses no self-hosted runners, and pins its actions by tag (`checkout@v4`, `setup-python@v5`) rather than by SHA. All 15 runs succeeded. | `ci.yml:1-34` |

## 2. Binaries and opaque blobs

| Item | Finding | Citation |
|---|---|---|
| Non-text files | Only 3 PNGs: `docs/architecture-4x-spark.png` (752 KB), `docs/benchmarks-4x-spark.png` (1.06 MB) and `docs/spark-ergo-v2-overview.png` (944 KB). Each is 2400x1350 RGB and has only IHDR/IDAT/IEND chunks. Each IDAT decompresses to exactly 1350x(1+7200) = 9,721,350 bytes, with no bytes left in the zlib stream and none after IEND. Nothing is hidden in them. | `file`; chunk walk |
| Vendored binaries | No `.so`, `.whl`, `.cubin`, `.ptx`, `.fatbin`, `.pt`, pickles or archives. Every `.so` the plugin loads is built by `nvcc` from `spark_ergo/csrc/*.cu` in the Dockerfile. | `Dockerfile:68-103` |
| Encoded strings | No base64 or hex runs of 120+ characters, and no hex byte arrays of 40+ entries. No bidi or zero-width Unicode in any file. | grep |
| Inline asm | PTX `asm` blocks for FP4 (E2M1) conversion in `spark_ergo/csrc/e2m1_hw.cuh:29,45,59`, and `dmb osh` in `prefill_rdma_ring.cu:91`. These are normal kernel code. | as cited |
| Patch | `spark_ergo/csrc/exl3-tile-output.patch` changes ExLlamaV3 `exl3_gemm_inner.cuh` in a temporary header copy so the GEMM can return its tile. It is a small, readable kernel change and nothing more. | `Dockerfile:72-73` |

## 3. Downloads

| What | URL / source | Pinned? | Where | Citation |
|---|---|---|---|---|
| Base image | `docker.io/vllm/vllm-openai@sha256:76fa1e0c…` (tag `amazon-fmr-ergo`) | **Yes, digest.** Docker Hub confirms this is the arm64 image of that tag in the official `vllm` org, pushed 2026-12-01. | Docker Hub, official | `Dockerfile:10`; `upstreams.lock.json:73-78` |
| apt packages | build-essential, cmake, git, rdma-core, perftest, libibverbs-dev, etc. | Versions not pinned (normal). They come from the base image's signed Ubuntu and NVIDIA apt repos. | official repos | `Dockerfile:35-53` |
| ExLlamaV3 fork | `https://github.com/vcruz305/exllamav3.git` | **Yes, full commit** `105936553aaa3d108fe144a3d4eea1e3286bb775`. It is built from source with `pip install --no-deps --no-build-isolation -e`, which downloads nothing. | GitHub, personal fork | `Dockerfile:11-12,56-58` |
| sparknet | `https://github.com/christopherowen/dgx-spark-networking.git` | **No, tag `v0.6.0`** (shallow clone). Today the tag resolves to `b01f350d`, which matches the lock file. | GitHub, personal | `Dockerfile:13,61-62`; lock `:53-59` |
| sparknet build backend | PyPI `setuptools>=77` (from sparknet's `pyproject.toml`) | No. `pip install` at `Dockerfile:63` lacks `--no-build-isolation`, so pip fetches it into a temporary build environment. | PyPI, official | `Dockerfile:63` |
| spark-ergo itself | local `COPY` | n/a. `--no-deps --no-build-isolation`, so nothing is downloaded. | | `Dockerfile:106-107` |
| Models | Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks, HawkBearPig/Ergo-dspark-EXL3-4bit | The README's `hf download` commands give no revision. The lock and `config/cluster.json:62-95` record revisions. At run time the recommended profile reads local paths, not HF. | Hugging Face | README.md:110-111; `render.py:338-345` |
| Listed but not fetched | tilelang (git), dgpp release `dgpp-0.3.3+…tar.zst` (prebuilt), MiaAI-Lab/exl3-fast-quant (branch `main`), CUDA 13.5 deb | These appear only in the lock file as documentation. No code or Dockerfile downloads them. The dgpp profile would rely on the prebuilt tarball. | | `upstreams.lock.json:60-98` |
| `bin/spark-ergo`, `pyproject.toml` | No downloads. The launcher only runs `python3 -m spark_ergo.cli`. pyproject registers a `vllm.general_plugins` entry point. | | | `bin/spark-ergo:1-4`; `pyproject.toml:14-15` |

### vcruz305/exllamav3 (the fork)

| Item | Finding |
|---|---|
| Owner | `vcruz305`. Account created 2015-12-30, 74 followers, 79 public repos, most of them DGX Spark / EXL3 serving recipes (several with 10-65 stars) plus `vllm-exl3` and `sglang-exl3`. It is an established community quantizer. |
| Fork | Forked from `turboderp-org/exllamav3` on 2026-09-02; last push 2026-12-05; 10 stars. |
| Pin | Commit `10593655…` (2026-12-04, "MiniCPM5 MoE: CUDA graphs…", unsigned). It is on the fork's `master`. `git describe` gives `v1.6.7-189`. Its merge base with upstream `master` is the upstream `v1.6.7` tag (`8c593e4e`, 2026-11-13). |
| Size of divergence | 189 commits ahead of upstream and 275 behind. 235 files changed (+35,121/-821), 74 of them in the CUDA extension `exllamav3/exllamav3_ext` (+7,189). The changes add DeepSeek-V4.1, Inkling-2, MiniCPM and mixed-K MoE support, GB10/aarch64 build guards, CUDA graphs and DSpark drafters. A few commits have authors with no GitHub link, and one merges third-party work (`r0b0tlab/exllamav3@4d083d25`). |
| Build scripts | `setup.py`, `pyproject.toml` and `requirements.txt` are **byte-identical to upstream v1.6.7**. `exllamav3/util/cuda_flags.py`, which setup.py runs, is also unchanged from upstream. Its only `subprocess` calls run `nvcc --help` and a ROCm SDK query. No download or network call happens at build time. |
| Extension sources | The C++/CUDA has no `system`, `popen`, `exec*`, sockets or network calls. The `dlopen` calls load only `libcuda.so` (`cuda_drv.cpp:42`, `cpu/moe_handoff.cu:100`). The only file write is the autotune cache at `$XDG_CACHE_HOME` or `~/.cache/exllamav3/autotune/coop_autotune_v1.bin` (`quant/coop_autotune.cu:113-192`), and that code is unchanged from upstream. `stloader.cpp:555` opens safetensors files for reading. Env reads are feature flags only. There are no large encoded literals in the added code. |
| Python side, fork additions | `exllamav3/__init__.py:59-75` raises the soft open-file limit up to the hard limit when the module is imported (it never lowers it). `exllamav3/model/net_transport.py` is a new TCP tensor channel. Nothing in the `exllamav3` package imports it, and spark-ergo does not use it. Engram caches go to `~/.cache/exllamav3/engram` (`modules/engram.py:61,130`), and only for DeepSeek-V4.1. |
| Other fork files | `exec(compile(...))` appears only in tests (`tests/cpu_dflash_source_harness.py:167,191` and others), to load functions from source. `trust_remote_code=True` appears only in `tests/deepseek_v41/engram_hash.py:184`. `eval/` downloads benchmark datasets. None of this is installed or run by the Dockerfile. |
| How spark-ergo uses it | It imports only the compiled extension: `from exllamav3.ext import exllamav3_ext` (`spark_ergo/vllm_plugin/kernels.py`). It also copies the extension's headers to compile its own kernels against them (`Dockerfile:72`). |

## 4. Privilege

| Item | Finding | Citation |
|---|---|---|
| sudo | Not used by any code. The README tells the operator to run `echo 3 \| sudo tee /proc/sys/vm/drop_caches` by hand. | README.md:142,195 |
| Container user | The image runs as root (`USER root`, never reset). The containers write as root to the mounted `/cache` and HF cache. Running `docker` from a normal account still needs Docker daemon access, which is root-equivalent on that host. | `Dockerfile:23`; `render.py:333-336` |
| docker run flags | `--network=host`, `--ipc=host`, `--gpus=all`, `--device=/dev/infiniband:/dev/infiniband:rwm`, `--cap-add=IPC_LOCK`, `--ulimit=memlock=-1:-1`, `--ulimit=stack=64M`, `--ulimit=core=0`, **`--security-opt=seccomp=unconfined`**, **`--security-opt=label=disable`**, `--shm-size=16g`, `--memory=112g`, `--cpuset-cpus=5-9,15-19` (dropped when `pin_container_cpus` is false), `--restart unless-stopped`. There is no `--privileged`, no `/:/` mount, and no other added capabilities. | `config/cluster.json:110-125`; `render.py:324-337` |
| Host mounts | `$HOME/.cache/huggingface` -> `~/.cache/huggingface` (rw), `$HOME/spark-ergo-cache` -> `/cache` (rw), the rank shard dir -> `/model` (ro), the drafter dir -> `/dspark` (ro). | `render.py:333-345` |
| /etc, systemd, ssh keys, authorized_keys, chmod/chown, sysctl, modprobe, nvidia-smi clocks | None of these appear anywhere in code or Dockerfile. `doctor` reads `lsmod`, `getconf PAGESIZE`, `uname` and `df` over ssh, read-only. | `spark_ergo/doctor.py:200-208` |
| ulimits inside processes | The ExLlamaV3 fork raises its own soft NOFILE limit. Upstream already raises the soft MEMLOCK limit to the hard one (`util/memory.py`). | see section 3 |
| Shard script | `scripts/shard_ergo_tp4.py:245` hard-links unchanged source files into the shard dir (on the same filesystem). Editing a shard file in place would also change the source copy. The serving mounts are read-only. | as cited |

## 5. Network

| Item | Finding | Citation |
|---|---|---|
| Telemetry | None in spark-ergo. vLLM usage stats are turned off with `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`, both in the image and in the run env. | `Dockerfile:29-30`; `config/cluster.json:134-135` |
| Outbound at build | github.com (two clones), the apt mirrors from the base image, PyPI (setuptools for sparknet, condition 1), Docker Hub (base image). | `Dockerfile` |
| Outbound at run | None from spark-ergo itself. The URLs in code are `127.0.0.1:8000` defaults, the documentation address `192.0.2.71` (`scripts/warm_prefix.py:97`), and the user-supplied `--base-url` for the eval and bench clients. If a profile names an HF repo instead of a local path, vLLM would download from HF. The recommended profile uses local paths. | `spark_ergo/cli.py:267`; `eval_gate.py:176-185`; `render.py:338-345` |
| API listener | `--host 0.0.0.0 --port 8000` on rank 0 is hardcoded, with no `--api-key`. With host networking it is reachable on every interface of the head node, including vLLM's `/metrics` endpoint. Ranks 1-3 run `--headless`. | `render.py:155-158` |
| Cluster control plane | Standard vLLM multi-node: `--distributed-executor-backend mp --nnodes 4 --master-addr <head mgmt IP> --master-port 29500`, with `VLLM_HOST_IP` set to each node's management IP. torch.distributed's TCPStore, Gloo and NCCL bootstrap are unauthenticated, and `all_gather_object` uses pickle. Anyone who can reach those ports during startup can interfere with the run. This is the normal vLLM multi-node risk, not something this repo adds. There is no ssh or remote-command channel at serve time. | `render.py:72-86,265-270` |
| RDMA | The custom prefill ring (`prefill_rdma_ring.cu`) registers a pinned UMA region with `IBV_ACCESS_REMOTE_WRITE` and uses RC queue pairs. Rank addresses and keys are exchanged over the torch.distributed Gloo group (`prefill_rdma_ring.py:723-729,775-791`). An RC QP accepts writes only from the QP it is connected to. sparknet works the same way (`sparknet/oneshot/runtime.py:424`; C proxy `_roce_proxy.c`). Neither has a socket listener of its own. | `prefill_rdma_ring.cu:363,385,915-942` |
| ssh | Used only by the `doctor --live` and `cluster status` subcommands: `ssh -o BatchMode=yes` with fixed read-only probe commands (`docker ps`, `ss -tln`, `uname`, `df`, …). The only text put into those commands is the shard path from our own config. It never launches containers. Users render the `docker run` commands and run them themselves. | `doctor.py:142-165`; `cluster.py:51-66` |
| sparknet (upstream) extras | sparknet's CLI tools `topology/discover.py:39,90` (ssh + `sudo -n lldpctl`) and `probe/fleet.py:131` (ssh) exist, but neither spark-ergo nor the Dockerfile calls them. At build time the Dockerfile only imports `sparknet.oneshot._proxy`, which runs `gcc` on its bundled C source. | sparknet v0.6.0 |

## 6. Obfuscation and code-execution risks

| Pattern | Finding | Citation |
|---|---|---|
| base64 / exec / eval / compile / marshal | None in spark-ergo (the `re.compile` hits are regexes). | grep |
| curl\|sh, wget\|bash | None. `curl` is installed by apt but never used in the Dockerfile. | |
| pip from non-PyPI index, git+https without hash | None. The ExLlamaV3 pin is a full commit hash. sparknet is pinned by tag only (condition 1). | `Dockerfile:56-63` |
| Prebuilt wheels or extensions fetched at build | None. | |
| `trust_remote_code` | Not set anywhere in spark-ergo. | grep |
| `torch.load` without `weights_only` | Only in two benchmark scripts, on a `--partials` file the user passes: `scripts/bench_prefill_comm_v2.py:339`, `scripts/bench_prefill_comm_v3.py:358`. Not on the serving path. | as cited |
| `shell=True` / network input to subprocess | None. All `subprocess.run` calls take argv lists. The remote ssh command strings are built from local config only. | `doctor.py:158`; `cluster.py:61` |
| Generated code | With `SPARK_ERGO_SM121_ATTN_PREFILL_MODE=reverse` (on in the recommended profile, `config/cluster.json:349`), the plugin rewrites vLLM's own `triton_unified_attention` source with a string replace, writes it to `/tmp/spark_ergo_tua_rev_<sha1>.py` and imports it. If a file with that name already exists, it is imported without checking its contents. Inside the container `/tmp` is private, so the risk is low. Outside a container, on a shared host, another user could plant that file. | `spark_ergo/vllm_plugin/prefill_long_ctx.py:146-164` |
| Library search paths | Several loaders fall back to `/tmp/lib*.so` when the `csrc/` build is missing (`prefill_fast_ops.py:34-37`, `prefill_fast_ops_v2.py:43-46`, `prefill_comm_v2.py:361-366`, `prefill_comm_v3.py:289`, `prefill_rdma_ring.py:507-512`). Many also take an env override (`SPARK_ERGO_*_LIB`, e.g. `grouped_prefill.py:148,168,198`, `flash_prefill_fp8_sm121.py:54`). The Dockerfile builds every one of these libraries, so the fallback is not reached in the image. Outside a container it is the same planted-file risk as the row above. | as cited |
| vLLM monkey-patches | `register()` patches vLLM internals (worker memory profiling, NCCL group priority, DSpark cache manager, top-k sampling, attention, communicator). These are performance and behaviour changes, with no I/O added. | `spark_ergo/vllm_plugin/__init__.py:138-181` |

## 7. Access to our data

| Item | Finding | Citation |
|---|---|---|
| HF token | spark-ergo never reads `HF_TOKEN` or the token file. The run mounts the whole host HF cache read-write into the container, so a stored token would be visible to everything in the image (vLLM, the plugin, the fork). Condition 4. | `render.py:222,334` |
| ~/.ssh | Never read. `doctor` passes `-F <ssh_config>` only when the nodes file sets it. | `doctor.py:142-152` |
| Env vars | The plugin reads only `SPARK_ERGO_*`, `SPARKNET_*` and a few NCCL/vLLM settings. Nothing is sent anywhere. | grep `os.environ` |
| Files written | Read-write mounts: `/cache` (TileLang cache, sparknet proxy cache in the image at `/opt/sparknet/roce`). `/tmp` (generated attention module). Opt-in trace dirs (`SPARK_ERGO_DECODE_TRACE`, `SPARK_ERGO_PREFILL_TRACE`, both off unless set; `decode_profiler.py:43`, `prefill_profiler.py:37`). The fork's autotune cache in `~/.cache/exllamav3` inside the container. | as cited |
| Prompts and outputs | Not logged or sent anywhere by spark-ergo. The `eval` and `bench` clients send only their fixed suites to the `--base-url` you give them. | `eval_gate.py:160-186` |
