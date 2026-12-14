# Ergo on four DGX Sparks

Amazon's [Ergo](https://huggingface.co/Amazon-FMR/Ergo) (1.1T mixture of experts, about 55B active, MXFP8 at about
1.1 TB) served on **four DGX Sparks (GB10)** by four community stacks, measured side by side: speed, long-context
retrieval, the fidelity of four 2.5-to-3-bit packs, and whether a greedy reply stays the same when other requests run
beside it. Two of the stacks changed their replies under load as shipped; this repo holds the patches that make them
exact and the tests that show it.

Paper: [Ergo on Four Sparks](https://www.zrresearch.org/research/ergo-on-four-sparks) (zrresearch.org).

## Results

| Stack | Decode, essay, 1 / 4 streams (tok/s) | Prefill at 33K / 262K (tok/s) | Replies equal to the request run alone |
|---|---|---|---|
| [Mia AI Lab's TensorFold recipe](https://github.com/MiaAI-Lab/Ergo-1.1T-DGX-Sparks), shipped | 36.6 / 79.9 | 1,968 / 1,362 | 7 / 62 |
| TensorFold with our exact mode | 32.7 / 75.2 | same as shipped | **62 / 62** |
| [spark-ergo](https://github.com/mjjjjaazing/spark-ergo), shipped | 33.6 / 69.8 | 2,170 / 1,824 | 3 / 52 |
| spark-ergo with our batch-invariant patches | 28.7 / 69.5 | 2,211 / 1,770 | **52 / 52** |
| [dgpp](https://github.com/HawkBearPig/dgpp) (measured two days earlier) | 38.1 / 78.3 | about 760 (to 136K) | 5 / 5 |

Greedy, drafts on, same client and Sparks. Fidelity against the MXFP8 release (KL on held-out text, lower is closer):
HawkBearPig 3.08 bpw 0.021, Mia AI Lab v2 2.5 bpw 0.036, Mia AI Lab 2.50 bpw 0.041, ours 2.5 bpw 0.059.

**Recommended:** TensorFold with our exact mode and Mia AI Lab's
[v2 2.5-bit pack](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw): exact under load, the second-closest pack
to the release, and the fastest exact decode. spark-ergo with our patches reads long prompts 9 to 30% faster.

## What is here

| Path | Contents |
|---|---|
| `BENCHMARK-LOG.md` | Every measurement, newest last, with its settings |
| `paper/` | The paper as MDX (the site's format) and HTML, and the converter between them |
| `batch-invariant/` | spark-ergo exact: patches `0001`-`0011`, the row-invariance unit test (`tools/row_invariance.py`), the scheduler test (`tools/sched_test.py`), the live tests (`tools/exact_max.py`, `tools/exact_long.py`), Codex reviews, kill log |
| `mia-tf/` | TensorFold: security review, launcher, the map of load-dependent paths (`variance-map.md`), the exact mode (`patches/engine-exact`, wiring in `patches/recipe-exact-wiring.diff`), the in-engine test runner and the exact-vs-shipped measurement |
| `tools/` | The speed client (`api_gates.py`), the fidelity harness (`gate_packs.py`) and helper scripts |
| `dgpp/`, `spark-ergo/` | Deployment settings used for those stacks |
| `review-spark-ergo.md`, `inventory.md` | Security review of spark-ergo; survey of Ergo engines and packs |
| `results/`, `logs/` | Raw outputs |

Site details (hostnames, addresses, user names) are replaced with placeholders throughout.

## Reproducing the exact builds

**spark-ergo:** apply `batch-invariant/patches/0001`-`0011` to spark-ergo at `e3ccaf8` and set:

```
SPARK_ERGO_SM121_FP8_GEMV_MAX_M=0  SPARK_ERGO_BI_LMHEAD_MM=1  SPARK_ERGO_BI_ROUTER=2  SPARK_ERGO_BI_ATTN=1
SPARK_ERGO_BI_SOLO_PREFILL=1  SPARK_ERGO_BI_PREFIX_ALIGN=8192  SPARK_ERGO_DECODE_RS_MIN_TOKENS=0
```

with sparknet's all-reduce capacity at 10 MiB. Every switch is off by default.

**TensorFold:** build Mia AI Lab's image from her recipe at `c488d86` with `mia-tf/patches/engine-exact` applied after
her 55 patches, and set `TF_ERGO_EXACT=1` on every rank. `TF_ERGO_EXACT_SKIP` turns single pieces off;
`TF_ERGO_ROWINV=<ids.json>` runs the in-engine row-invariance test instead of serving.

Sources and versions are in the paper's appendix.

## License

Apache-2.0 (see `LICENSE`). The patches modify spark-ergo and TensorFold, which keep their own licenses.
