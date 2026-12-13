# Ergo 1.1T recipe: engine-side security review (TensorFold + 55 patches)

Date: 2026-12-13. Read-only review: nothing was built, installed, imported or run. Source was cloned as data and patches applied with `git apply` only.

- TensorFold clone: `tensorfold/` (detached at `bf1a2eb229fca83bda61125122b22c4edd5a5033`)
- Patched scratch tree: `tf-patched/` (a git worktree of the same commit with the patches applied)
- Recipe: `recipe/` @ `c488d867`

Citations are `path:line` in the patched tree (`tf-patched/`) unless noted.

## Verdict

**Pass with conditions.** I found no telemetry, update check, exec call, encoded blob, prebuilt binary or network call in the patches or on the default `serve` path. Every outbound HTTP client in the engine is opt-in through a flag or a separate subcommand that the recipe does not use. The conditions are about exposure and come from the recipe's configuration, not from hidden behavior.

Conditions:
1. Set an API key (`--api-key-file`, mode 600, or `TENSORFOLD_API_KEY`), or bind `--host` to a specific internal address. The recipe defaults to `HOST=0.0.0.0` (`recipe/scripts/config.sh:72`) with no key, so the server only logs "warning: non-loopback server has no API key; requests are open" (`zig/src/server/serve.zig:169`).
2. Keep `--vision-urls` and `--cortheon` off (both default off). Do not use the `pull`, `benchmark --upload`, `chat`, `launch` or `web` subcommands on the nodes.
3. Keep the fabric ports on the private link. The NCCL root port (`--master-port`, which the recipe sets from `NCCL_PORT`) speaks NCCL's unauthenticated bootstrap, as NCCL always does. TensorFold's own rank link on `master_port+7` is authenticated by the rank secret.
4. Know that `--no-update-check` and `TENSORFOLD_NO_UPDATE_CHECK=1` do nothing in the native binary because it has no update check (details in section 4). `TENSORFOLD_NO_LIVE=1` only turns off a terminal status line.

## 1. Clone and patch application

- `git clone` of `https://github.com/ashhart/TensorFold.git`, then `git checkout --detach bf1a2eb2...`.
- All 55 patches (38 in `engine/`, then 17 in `engine-mul1/`, in filename order) passed `git apply --check` and applied cleanly. Result: 47 tracked files modified (+15,199/-203) and 13 new files (about 28.5k lines, mostly `zig/src/families/ergo/*`, `zig/kernels/cuda/ergo/*`, `zig/src/fabric/tp/roce_multi_ring.zig`, `zig/src/server/extra_eos.zig`, `zig/build/ergo.zig`).
- Every patched path is under `zig/`. The patches contain no binary hunks, no mode changes, no symlinks, no renames and no deletions; the only headers are 13 `new file mode 100644`.
- `engine-mul1/0016` and `0017` are bare unified diffs without `diff --git` headers. They still apply under `git apply`.

## 2. Accounts and history

- **ashhart** (GitHub user "Ash", company "TensorFold Labs LTD", blog tensorfold.dev): account created 2020-09-25, 40 public repos, 431 followers.
- **ashhart/TensorFold**: repo created 2026-06-19, but its root commit is dated 2026-09-25 (history appears re-imported). It has 2,742 stars, 586 forks, 419 open issues and was last pushed 2026-12-13. GitHub lists 222 contributors; ashhart has about 11.2k commits and the next largest is jschmied with about 1k. The history is very high-velocity and agent-driven: 14,080 commits up to the pin, many `lead/train-*` branches, and main is 4,899 commits ahead of the pin nine days later.
- **Pinned commit `bf1a2eb2`**: authored 2026-12-04 17:40 UTC by ashhart, message "changelog: #6098 under Unreleased", unsigned. It **is an ancestor of `main`** (default branch): `git merge-base --is-ancestor` is true and the compare API shows main "ahead_by 4899, behind_by 0". It is also contained in `release/1.4.x` branches.
- **MiaAI-Lab** (User account "Mia's AI Lab", blog x.com/MiaAI_lab): created 2021-04-22, 153 public repos, 2,879 followers.
- **MiaAI-Lab/Ergo-1.1T-DGX-Sparks**: created 2026-12-09, 5 stars, 2 forks.

## 3. Build-time network access

`build.zig.zon` has `.dependencies = .{}`, so Zig's package manager fetches nothing. The build steps that `zig build native grammar` runs are all local: nvcc fatbin compiles (`zig/build/cuda_fatbin.zig:19`, `zig/build/tp.zig:43`), `nvcc --version` (`zig/build/cuda.zig:70`), and `git -C <xgrammar> describe --tags --exact-match` (`zig/build/grammar.zig:105`), which checks that the xgrammar checkout is at the pinned tag. The `native` step installs no fatbins from the tree: kernels are compiled from source by `-Dnvcc` and embedded (`zig/build/cuda.zig:75-82`). `-Dfatbins` (prebuilt fatbins) is not passed. The Python-invoking steps (for example `check-pdl-loads`) are not dependencies of `native` or `grammar`.

All network fetches happen in the recipe's Dockerfile (`recipe/docker/Dockerfile`):

| Fetch | Pinned? |
|---|---|
| `nvidia/cuda:13.3.1-devel-ubuntu24.04` and `-runtime-` base images | By tag only, not digest |
| `apt-get install` (ca-certificates curl git xz-utils cmake libibverbs-dev; runtime: libibverbs1 ibverbs-providers rdma-core) | No (distro mirror, unpinned versions) |
| Zig 0.17.0 aarch64 tarball from ziglang.org | Yes, SHA-256 is required (`ZIG_SHA256`, recipe default `9e8d1166...`). I checked it against ziglang.org's `index.json`: it **matches** (release dated 2026-10-01). |
| xgrammar `git clone --depth 1 --branch v0.2.8 --recurse-submodules` | Yes: the HEAD commit must equal `97787376...` (verified upstream: tag v0.2.8 resolves to that commit) and must be exactly tag v0.2.8. Submodules (cpptrace, dlpack, googletest) are fetched at the gitlink commits pinned in that tree; picojson is vendored. The build uses only `include/`, `cpp/`, `3rdparty/picojson`, `3rdparty/dlpack/include`, with cpptrace off (`zig/build/grammar.zig:111-119`). |
| TensorFold `git fetch --depth 1 origin <TF_REF>` | Yes, when `TF_REF` is a 40-hex SHA, which the recipe default is (`recipe/scripts/config.sh:38`). The Dockerfile fails if the fetched HEAD differs. |

## 4. Runtime network behavior (patched engine)

**Flags that the recipe sets:**
- `--no-update-check` is accepted as a no-op flag (`zig/src/server/cli.zig:127`). No native code reads it, and no update-check code exists anywhere in `zig/src`. `TENSORFOLD_NO_UPDATE_CHECK` appears only where the benchmark subcommand sets it for its child (`zig/src/server/benchmark_server.zig:87`). The update check belongs to the separate Python/Electron front ends (for example `app/electron/cluster-node/native-adapter.ts:42`), which are not built here.
- `TENSORFOLD_NO_LIVE=1` turns off the TTY status-line ticker (`zig/src/server/live.zig:105-109`, `zig/src/server/serve.zig:342`). That ticker is local terminal drawing with no network access.

**The default `serve` path makes no outbound connections:**
- The model argument must be a local directory or an HF repo id already in the local cache; nothing is downloaded ("no downloads: the cache must hold it", `zig/src/server/hub.zig:22-46`). `--chat-template` and the tokenizer are local files.
- No telemetry exists. The `benchmark_upload.zig` client (`https://tensorfold.dev/api/benchmarks/v1`, `https://huggingface.co/api/models/`, lines 10-11) runs only under the `benchmark` subcommand (`zig/src/server/main.zig:110-115`).

**Every outbound client in the engine** (from a sweep for `std.http.Client`, `connect`, `HostName` and `getaddrinfo`):

| Client | When it is active |
|---|---|
| `cli/pull*.zig` (Hugging Face, `cli/pull_auth.zig:10`) | `tensorfold-native pull` subcommand only |
| `server/media_fetch*.zig`: HTTPS image/video URLs in requests, public-IP only, 3 redirects, 10 s/30 s | Only with `--vision --vision-urls`. Otherwise refused (`zig/src/server/vision_inputs.zig:88-90`, `zig/src/server/videos.zig:32-34`) |
| `server/cortheon/*`: web search (DuckDuckGo, Brave with `BRAVE_SEARCH_API_KEY`) and page fetch | Only with `--cortheon` (`zig/src/server/server.zig:153`, `zig/src/server/serve.zig:258-259`). A request cannot turn it on. |
| `benchmark_*`, `chat_cli*`, `launch_cli`, `slide_*_cli`, `web_cli` | Separate subcommands |
| Other families' rank links (DeepSeek, FlashNext, Nemotron, HIP) | Not loaded for `model_type` ergo |

**Subprocesses on the serve path:** none for Ergo. `pdf_worker` needs `--vision-pdf`, `drama_voice_tool` applies only to speech models, and the `launch`/`web`/`benchmark`/`tfq3` children belong to subcommands.

**Listeners for this recipe (TP=4):**
1. **HTTP API on rank 0.** It binds `--host`/`--port`; the engine defaults to `127.0.0.1:8080` (`zig/src/server/cli_args.zig:9-10`), and the recipe overrides this to `0.0.0.0:8888`. It can bind a specific address (`zig/src/server/serve.zig:376-385`) or use `--unix-socket PATH` or `--listen-fd N`. Ranks 1-3 serve no HTTP (`zig/src/server/main.zig:199`).
2. **NCCL root on `--master:--master-port`.** `--master`/`--master-port` become `NCCL_COMM_ID` (`zig/src/cuda/rendezvous.zig:1-15`); the recipe also sets `NCCL_COMM_ID=${MASTER_ADDR}:${NCCL_PORT}`. Rank 0 calls `ncclGetUniqueId` and broadcasts it (`zig/src/fabric/tp/tp.zig:63-64`). NCCL then opens its own ephemeral bootstrap and socket ports on `NCCL_SOCKET_IFNAME`, plus IB/RoCE transport on `NCCL_IB_HCA`. libnccl is loaded by `dlopen` from the runtime image (`zig/src/fabric/tp/tp.zig:58`). NCCL's protocol has no authentication.
3. **TensorFold TP bootstrap and plan link** on `master_port + 7` (`zig/src/families/ergo/native.zig:2046-2048`; with the recipe default `NCCL_PORT=29580` that is 29587). Rank 0 listens on the `--master` address; it falls back to 0.0.0.0 with a warning only if that name resolves to loopback (`zig/src/fabric/tp/sock.zig:68-78`, `zig/src/fabric/tp/bootstrap.zig:42-47`). Every connection proves the group key from `--rank-secret`/`TF_RANK_SECRET_FILE` (at least 32 bytes) before any other byte crosses (`zig/src/fabric/tp/bootstrap.zig:56-60`, `zig/src/platform/rank_auth.zig:1-25`).
4. **RoCE verbs** (`TF_COMM_BACKEND=roce`): RC QPs on the CX-7 HCAs. Their connection records are all-gathered over link 3 (`zig/src/fabric/tp/roce_multi_verbs.zig:50`, `zig/src/fabric/tp/roce_multi.zig:410-441`), so no extra TCP port is opened. The patches register a 256 MiB host buffer with `access_local_write | access_remote_write` for the new ring all-reduce (`zig/src/fabric/tp/roce_multi_ring.zig:1-24`; see the `ibv_reg_mr` hunk in the `roce_multi_verbs.zig` diff). This is normal RDMA practice, and it is reachable only by the connected peer QPs.

**API key / bearer auth:** yes. Keys come from `--api-key KEY` (repeatable), `--api-key-file PATH` (must be mode 600 with no group or other access, reread on change or SIGHUP; lines are `label[scope]: key` with scopes `inference`, `read`, `inference,read` or `admin`), and `TENSORFOLD_API_KEY` (comma-separated). See `zig/src/server/cli.zig:45-46`, `zig/src/server/auth.zig:39-160`, `zig/src/server/auth_scope.zig:28-59`, `:79`, `zig/src/server/serve.zig:160`. Keys are stored as SHA-256 digests and compared in constant time. Requests present them as `Authorization: Bearer <key>` or `x-api-key: <key>` (`zig/src/server/auth.zig:200-222`). With keys set, every route needs a key except `/`, `/health`, the static `/slide` page and its JS, and, with `--metrics-open`, `/metrics`, `/v1/metrics` and `/v1/load` (`zig/src/server/auth.zig:282-288`). `--allowed-host` and `--allowed-origin` add Host and Origin checks (`zig/src/server/request_guard.zig:20-50`).

## 5. What the 55 patches change

| Group | Patches | Change |
|---|---|---|
| Ergo family bring-up | engine/0001-0004 | New `families/ergo` (config, loader, forward, TP4 engine, lane backend), CUDA kernels (`ergo/glue.cu`, `attention.cu`, `dspark.cu`), EXL3 expert kernels, FP8 KV cache, DSpark drafter, build registration (`zig/build/ergo.zig`, `cuda_kernels.zig`, `cuda_engines.zig`, `native/cuda_families.zig`) |
| Server: stop tokens and logging | 0083 | `TF_EXTRA_EOS` env adds extra stop tokens by name (`zig/src/server/extra_eos.zig`); a log line for rejected Inkling2 tool calls |
| Server: Ergo markup | 0084 | Reasoning close `<ctrl2>` and tool-call `<ctrl3>..<ctrl4>` parsing (`zig/src/server/reply_text.zig`, `tool_parse.zig`, `server.zig`) |
| Tokenizer | 0085 | Fallback in masked encoding when the tokenizer has normalized non-special added tokens. User spans are then encoded with plain BPE (no added-token matching), and the result is refused if any special id appears (`zig/src/server/hf_text.zig:325-381`). User text still cannot produce control tokens. |
| Speed rounds 1-34 | 0086-0116 | Kernel tuning (cp.async, Q8/FP8 tensor-core paths, W8A8, split-K, attention pipelines), speculative-tree and sampler work (dynamic and deep trees, Gumbel and rejection sampling, Markov head, calibration), lane-scheduler tweaks in `core/lanes/*`, RoCE collectives (fused sums, reduce-scatter, a new dual-HCA ring all-reduce, larger slot cap), and `ncclReduceScatter` added to the NCCL vtable |
| mul1 codebook | engine-mul1/0001-0015 | EXL3 mul1 codebook support (including K5 2.5 bpw) and decode/prefill tuning rounds 35-46 |
| C1 fixes | engine-mul1/0016-0017 | A k-index fix in an EXL3 MMA kernel; a "C1 reach" tree-pricing feature |

**Flags for anything outside normal inference-engine work:**
- I scanned all 43,777 added lines (diff `+` lines plus new files). They contain no `system`, `popen`, `exec*`, `fork`, `posix_spawn`, `dlopen`, `process.Child`, `std.http`, `getaddrinfo`, `socket(` or `connect(` calls and no URLs. The single regex hit is `H.bind(p)`, a Zig vtable helper.
- **File I/O added:** the loader reads `<model_dir>/config.json` (`zig/src/families/ergo/load.zig:414-416`), plus an anonymous `mmap` for the RoCE ring. There is one odd but harmless item: `std.c.access("/tmp/ergo-c1-control", 0)`, an existence check that switches C1 tree pricing on and off for A/B tests, and only when `TF_ERGO_C1_AB=1` (default off) (`zig/src/families/ergo/native.zig:1771`, `:2121`). It writes nothing. The new Ergo files contain no other writes, dumps or `std.debug.print`.
- **Blobs:** none. No base64-like run of 80 or more characters (the two hits are `// ====` comment rules), no line with 8 or more hex literals, no binary patches, and no embedded cubin, fatbin or PTX. The four non-ASCII lines are DSML markers and em dashes in comments. Inline CUDA is ordinary kernel source compiled by nvcc at build time.
- **Configuration surface:** the patches add many `TF_ERGO_*` and `TF_TP_ROCE_*` env knobs (about 128 distinct `TF_*` names read in `families/ergo`). All of them are performance or behavior switches.

## 6. Binaries and opaque blobs in the TensorFold tree

The 16,478 tracked files include no ELF, Mach-O or PE executables, no `.so`, `.a` or `.o` files, no `.cubin`, `.fatbin`, `.ptx` or `.whl` files, and no archives other than test data. That test data is 71 `.bin` fixtures (all at most 372 KB, under `zig/tests/fixtures`, `zig/src/**/fixtures`, `zig/src/fabric/stage/fixtures`), 5 `.npy`, 5 `.gz` (gzipped JSON headers and logs in fixtures and `docs/receipts`) and 1 `.xz` (a text corpus in `docs/receipts`). Large hex arrays in non-test source are the TFQ5 FP16/E4M3 lookup tables (`zig/src/core/tfq5_tables.zig`, a monotone numeric table), a torch pickle test vector (`zig/src/core/torch_pth.zig:481`, inside a test) and engram hash constants (`zig/src/families/deepseek_v41/engram_hash.zig`). The `@embedFile` fatbins (for example `zig/src/cuda/kernels.zig:8`) embed build outputs, not checked-in images. The optional `/slide` web page pulls three.js from cdn.jsdelivr.net in the viewer's browser (`zig/src/server/slide.html`); the server itself does not fetch it.

## 7. API surface

**Routes** (`zig/src/server/routes.zig:42-226`). Beyond OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/embeddings` and `/v1/responses`, the server exposes:
- Anthropic `/v1/messages` and `/v1/messages/count_tokens`
- Ollama `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`
- Tokens: `/tokenize`, `/v1/tokenize`, `/detokenize`, `/v1/detokenize`, `/apply-template`, `/v1/apply-template` (`zig/src/server/tokens.zig:18`)
- Status: `/health` (always open), `/metrics`, `/v1/metrics`, `/v1/load`, `/stats`, `/dashboard`, `/memory`, `/v1/memory`, `/v1/benchmark/manifest`, `/v1/execution/witness` (needs `--execution-witness`)
- Admin-like:
  - `POST /v1/requests/{id}/cancel` and `POST /v1/prompt_cache/flush`. Keyless, these accept only a direct loopback peer with no proxy headers; keyed, they need an admin key (`zig/src/server/cancel_ids.zig:102-110`, `zig/src/server/cache_flush.zig:80-90`).
  - DELETEs on `/v1/slide/*`, `/v1/recall`, `/v1/imprint` and voices. Keyless, these are loopback-only (`zig/src/server/keyless_local.zig`).
  - Feature-gated routes: `/v1/imprint/*` (needs `--learn-conversations`), `/v1/slide/*` (`--slide`), handover (`--handover`), `/v1/voices` POST (manage voices), and `/v1/rerank`, `/v1/score`, `/v1/ocr`, `/v1/audio/speech`, `/v1/images/generations`, `/v1/systemone`, `/v1/decisions`. Those last routes answer only for engines with the matching capability.

The server has **no shutdown, file-read, exec or debug-eval endpoint**. No request field takes a server file path. Keyless on 0.0.0.0, the read-only status routes (`/dashboard`, `/stats`, `/memory`, `/v1/benchmark/manifest`, `/v1/models`) and all inference routes are open to anyone who can reach the port.

**Logprobs:** the server code supports `logprobs`/`top_logprobs` (0-20) on chat, integer `logprobs` on `/v1/completions`, and `prompt_logprobs`/`echo` (non-streaming `/v1/completions`) (`zig/src/server/fields.zig:316-349`, `zig/src/server/completion_echo.zig:12-26`). For Ergo, though, they are **refused**: the generic CUDA host sets `logprobs = backend.vtable.first_row != null` and `prompt_logprobs = backend.vtable.prompt_rows` (`zig/src/native/cuda.zig:482-483`), and the Ergo lane backend sets neither (`zig/src/families/ergo/native.zig:269-289`). A request with `logprobs: true` gets 400 "logprobs are not supported by this model or backend", and `prompt_logprobs` and `echo` get the same treatment. The same backend also has no `first_masked` (structured output / `response_format` grammar is unavailable) and no penalties (nonzero presence or frequency penalty is refused).

**`/tokenize`:** yes, `/tokenize`, `/v1/tokenize`, `/detokenize`, `/v1/detokenize` and `/apply-template` (POST; inference scope when keyed).

**Per-request draft off:** yes. A body field `"draft": false` sets `Request.drafts = false` (`zig/src/server/chat.zig:297-298`). The lane engine then takes one row per step with no family MTP or draft windows (`zig/src/core/lanes/engine.zig:155`, `:186`, `:226`; `zig/src/core/lanes/drafted.zig:164`, `:181`). Ergo's DSpark drafter is wired as the family MTP path (`zig/src/families/ergo/native.zig:292-312`, `.mtp = drafting`), so the switch should apply. I confirmed this by reading the code only, not at runtime. `--no-drafts` turns drafting off server-wide.
