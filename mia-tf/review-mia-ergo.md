# Security review: MiaAI-Lab/Ergo-1.1T-DGX-Sparks @ c488d86 (+ TensorFold ashhart @ bf1a2eb2, 55 patches)

Reviewed 2026-12-13 09:10-09:30, read-only (clone as data; nothing built or run during the review). Recipe scripts
reviewed in the main session; the engine (TensorFold source, the 55 patches, build and runtime network behavior) by a
read-only agent: full engine notes with file:line citations in review-engine-notes.md.

## Verdict: PASS WITH CONDITIONS

No telemetry, no update check, no exec or network calls in the patches, no encoded blobs, no prebuilt binaries in the
recipe or the engine tree. The image builds from source with pinned refs (TensorFold by full SHA and checked, xgrammar
v0.2.8 by commit and tag, Zig 0.17.0 tarball by SHA-256); only the nvidia/cuda base images (by tag) and apt packages
are unpinned (normal). The default `serve` makes no outbound connections. The exposure is in how the recipe serves.

Conditions (all applied in our wrapper, ../mia-tf/launch):
1. API key + address: the recipe binds HOST=0.0.0.0 with no key (config.sh:72; the engine only warns). We pass
   `--host` = spark-max's fleet LAN address and the key via TENSORFOLD_API_KEY in an --env-file (0600); never on argv.
2. Keep `--vision-urls`, `--cortheon` off (default off); never run `pull`, `benchmark --upload`, `chat`, `launch`, `web`.
3. Fabric ports stay on the private CX-7 link: NCCL root (29580, unauthenticated like all NCCL) and TensorFold's
   rank link on master_port+7 (29587, rank-secret authenticated) bind the master address (10.0.9.10, port 1 of
   the CX-7, switch fabsw1 only).
4. `AUTO_DOWNLOAD=0`; weights are local/NFS paths staged from our library at pinned revisions with sha checks;
   HF_HUB_OFFLINE=1 (recipe default). `--no-update-check` / TENSORFOLD_NO_UPDATE_CHECK are no-ops (no update code).
5. Containers as user (uid 1000, the recipe default CONTAINER_USER). `--network host --ipc host
   --device /dev/infiniband --ulimit memlock=-1` are what RDMA needs (same as spark-ergo); no --privileged, no
   seccomp/apparmor changes, no host HF-cache mount (only /model and /dspark read-only, the CUDA cache dir, templates,
   the rank secret).
6. NFS: her prepare step demands an /etc/exports entry for the model dir (sudo). We use spark-max's existing read-only
   export of ~/.cache/huggingface (fsid=0, ro, root_squash, to 10.0.9.11-13 only) and create the same docker
   `local` NFS volumes by hand (`device=:/hub/models--.../snapshots/<sha>`); no export changes, no sudo.

## Recipe scripts (main session)
- Account/history: MiaAI-Lab (since 2021, 153 repos). Repo created 2026-12-09, 2 commits (2026-12-13), unsigned,
  Apache-2.0, 5 stars. Only non-text file: .github/image.webp (banner). No long base64/hex runs.
- start.sh/stop.sh/prepare.sh/nodes.sh/config.sh/switchless.sh/memavail.sh/tests: bash only. ssh to the three
  workers (docker run/stop/inspect, volume create, rank secret written 0600 to /tmp on workers, docker save|ssh load),
  `sudo -n exportfs -v` only as a read-only check fallback, no package installs, no curl|sh. AUTO_DOWNLOAD=1 default
  would run `hf download` without --revision (we set 0). stop.sh only removes containers labeled tf.recipe=ergo-spark.
- Dockerfile: multi-stage nvidia/cuda:13.3.1-devel/runtime-ubuntu24.04 (by tag), apt git/curl/cmake/libibverbs,
  Zig tarball SHA-256 checked, xgrammar commit+tag checked, TensorFold fetched by SHA and verified, patches applied with
  `git apply --check` in order, BUILD-INFO records every patch sha256. No secrets, no network at runtime.

## Engine (agent; details in review-engine-notes.md)
- API key: `--api-key`, `--api-key-file` (0600, labels/scopes), or TENSORFOLD_API_KEY; Bearer or x-api-key.
- Logprobs: the server code supports them but the Ergo backend refuses `logprobs`, `prompt_logprobs`, `echo` (400), and
  `response_format` / presence / frequency penalties. So our server-logprob KL gate cannot run on this engine.
- Per-request drafting off: `"draft": false`; whole server: `--no-drafts`.
- Extra routes: Anthropic/Ollama compatibility, /health (open), /metrics, /stats, /dashboard, /memory (key-gated when
  keys are set), cancel/flush loopback-only or admin key. No shutdown/file/exec/debug endpoint.
- Not covered: xgrammar's source (checked only against its pinned commit). A clean review is not an audit.
