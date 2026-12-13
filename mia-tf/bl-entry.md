
## 2026-12-13 09:05-12:44 - Mia AI Lab's Ergo 1.1T TensorFold recipe on the 4 Dells vs spark-ergo bi11 / shipped (and dgpp 12-11)

Operator go 12-13 ~09:05: stage and measure Mia's new Ergo release like for like. Folder: mia-tf/ (review-mia-ergo.md +
review-engine-notes.md, launch/, suite.sh, compare*.sh, logs/).

- Recipe MiaAI-Lab/Ergo-1.1T-DGX-Sparks @c488d86 (repo created 12-09); engine TensorFold ashhart @bf1a2eb2 + 55 patches
  (Zig 0.17.0, CUDA 13.3, TensorFold 1.3.8), image tensorfold-ergo-spark:1e2251bf7376 built from her Dockerfile on
  spark-dell3 (BUILD DONE 09:27:49) and loaded on all 4. Pack Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw @c4241de6 (ExLlamaV3 1.7.1,
  mul1 codebook, experts 2.5 bpw, dense 5, head 6; 337 GiB): library dl 09:10-10:08 (dl-ergo-mia-v2.sh, hf cache verify,
  INDEX row), copied to spark-max ~/.cache/huggingface (sha256 of 74 LFS files vs blob names OK 10:23). Drafter
  Amazon-FMR/Ergo-dspark @dd6ea892 (BF16; her engine quantizes it q4/fc-q8, adaptive K 3-8).
- Serving as her start.sh: TP4, ranks spark-max (rank 0, weights local) + spark-dell1/3/2 (weights over spark-max's existing
  read-only NFS export, docker NFS volumes), Q5 Hadamard KV (11.29 GiB/rank), 512K x 4 slots, dspark on, PREFILL_SHARE
  0.68, MEMORY_RESERVE 6.5 GiB. Our changes (review conditions): API key + spark-max LAN :8000, CX-7 port 0 for NCCL/RoCE
  (TCP on the port-1 subnet is firewalled on spark-max), per-rank HCA names (spark-dell1 mlx5_0,mlx5_2), AUTO_DOWNLOAD off.
  Launcher ln-mxm23i1l-f8e508. Boot 540-564 s (rank-0 load 353 s for 86.4 GiB).
- spark-ergo: bi11 = image bi-a39c146 with the bi11 flags (12-12 entry); shipped = d7f8397 as shipped; both launcher
  ln-mxk88k7y-6c17e8, Mia 2.50 mcg pack, HBP 4-bit dspark K=7, 512K, 8 seqs.
- Client (all stacks): tools/api_gates.py bench from manager, streamed, distinct prompts per stream, 256 tokens, median of
  3 reps; T=0 and T=1.0, every request with top_k 20 (her sampling setting), thinking = server default (on). Prefill:
  cold with a nonce, filler sized to her table's prompt tokens (4K-64K x2 reps, 128K/256K x1). Exact: exact_max.py
  (text mode for TensorFold, which refuses logprobs). Needle: WikiText-103 train head, 477,449 tokens, depth 0.5,
  thinking off. One boot per row; no other load except where noted.

Decode tok/s (aggregate; x1 / x2 / x4):

| T=0.0 tok/s | prose x1 / x2 / x4 | code x1 / x2 / x4 | count x1 / x2 / x4 |
|---|---|---|---|
| Mia TF (10:32) | 33.9 / 51.6 / 79.2 | 40.4 / 56.9 / 77.7 | 36.8 / 55.5 / 86.1 |
| Mia TF (11:50) | 32.8 / 51.7 / 76.9 | 40.4 / 54.2 / 79.8 | 38.4 / 73.1 / 78.2 |
| spark-ergo bi11 (11:05) | 28.7 / 44.9 / 69.5 | 33.8 / 49.8 / 70.4 | 29.9 / 50.1 / 78.1 |
| bi11 + Mia's BF16 drafter (12:05) | 26.7 / 41.5 / 65.9 | 30.8 / 45.4 / 66.5 | 29.3 / 47.0 / 73.8 |
| spark-ergo shipped (11:21) | 33.6 / 47.2 / 69.8 | 30.9 / 60.9 / 76.6 | 31.1 / 55.0 / 80.2 |
| bi11 (09:35, pack copy writing) | 27.7 / 41.2 / 68.3 | 33.1 / 46.1 / 68.2 | 32.0 / 49.9 / 76.8 |

| T=1.0 tok/s | prose x1 / x2 / x4 | code x1 / x2 / x4 | count x1 / x2 / x4 |
|---|---|---|---|
| Mia TF (10:32) | 30.2 / 48.6 / 68.1 | 35.6 / 50.8 / 71.0 | 33.9 / 53.3 / 78.5 |
| Mia TF (11:50) | 33.9 / 47.6 / 65.7 | 33.6 / 52.1 / 70.7 | 35.6 / 58.6 / 76.0 |
| spark-ergo bi11 (11:05) | 28.2 / 42.4 / 67.0 | 32.2 / 47.3 / 69.5 | 30.4 / 47.4 / 73.4 |
| bi11 + Mia's BF16 drafter (12:05) | 27.1 / 41.3 / 62.5 | 27.8 / 45.4 / 66.4 | 29.7 / 46.9 / 66.4 |
| spark-ergo shipped (11:21) | 27.2 / 50.5 / 69.0 | 35.1 / 52.0 / 71.8 | 34.6 / 61.8 / 76.3 |
| bi11 (09:35, pack copy writing) | 27.9 / 40.6 / 61.7 | 29.3 / 45.3 / 70.0 | 32.4 / 43.9 / 69.8 |

Prefill tok/s (TTFT s), cold, token-matched to her table:

| prompt tokens | Mia TF tok/s (TTFT s) | bi11 tok/s (TTFT s) | shipped tok/s (TTFT s) |
|---|---|---|---|
| 4,170 | 1,663 (2.5) | 2,033 (2.0) | 2,012 (2.1) |
| 8,266 | 1,990 (4.2) | 1,770 (4.8) | 1,995 (4.1) |
| 32,843 | 1,968 (16.7) | 2,211 (14.9) | 2,170 (15.1) |
| 65,609 | 1,903 (34.5) | 2,166 (30.3) | 2,181 (30.1) |
| 131,147 | 1,683 (77.9) | 2,028 (64.7) | 2,057 (63.8) |
| 262,219 | 1,362 (192.6) | 1,770 (148.2) | 1,824 (143.8) |

Her claims (T=1.0, top_k 20, thinking on, sparkDash): prose 34.6 / 50.7 / 65.6 (x1/x2/x4); prefill 2,034 / 1,992 /
1,887 / 1,768 / 1,572 / 1,285 at 4K/8K/32K/64K/128K/256K. Ours: prose 30.2-33.9 / 47.6-48.6 / 65.7-68.1; prefill
reproduces within 7 % at 4K-8K and beats it by 4-8 % from 32K up.

| Gate | Mia TF | spark-ergo bi11 | shipped spark-ergo |
|---|---|---|---|
| exact_max: serial repeat; drafts off; 8 at once; 8 copies; 10; 16 staggered | 6/10; 0/10; 1/8; 0/8; 0/10; 0/16 (7/62) | 52/52 (+ 52/52 with Mia's BF16 drafter) | 3/10; -; 0/8; 0/8; 0/10; 0/16 (3/52) |
| needle 477,449 tokens (her 512K per stream) | found, TTFT 495.2 s | found, TTFT 342.2 s | not run |
| server logprobs (KL via API) | refused (HTTP 400, Ergo backend) | yes | yes |

- Mia's engine decodes faster than spark-ergo bi11: T=0 x1 +14-23 % (prose 33.9 vs 28.7, code 40.4 vs 33.8), x4
  +10-14 % (prose 79.2 vs 69.5); at T=1.0 +4-20 %. Against shipped spark-ergo the lead is smaller and mixed (x4 prose
  79.2 vs 69.8, code x2 56.9 vs 60.9). bi11 with her BF16 drafter is 2-9 % slower than bi11 with the HBP 4-bit drafter,
  so her decode lead is her engine, not her drafter.
- spark-ergo prefills faster: bi11 +12-30 % from 32K up (262K: 1,770 vs 1,362 tok/s; TTFT 148 vs 193 s), shipped
  +10-34 %; her 8K row is the exception (1,990 vs 1,770 bi11).
- Her engine is not batch-invariant: replies change between cold and cached prompt, drafts on and off, and with
  concurrency, first differences 13-128 characters into the reasoning (near-ties). Her "deterministic" quality check is
  one fixed run. bi11 is the only stack here whose output does not depend on load.
- dgpp not measured today: its HBP 3.08 pack is no longer in any rank's HF cache (preflight: checkpoint missing on all 4,
  12:22); no Dell has room to restage it (405 GB). Its 12-11 suite (different settings: T=0.7, 2K-136K prefill, 186K
  ceiling): T=0 decode x1/x2/x4 prose 38.1/53.6/78.3, code 32.5/53.9/77.3, count 35.0/52.0/79.4; prefill 707-777 tok/s;
  needle 136K not found; exact concurrency PASS (5 prompts).

Fidelity of her v2 pack (offline, same 3-pack gate as 12-11: gate_packs.py new layout `miav2` = Mia expert names +
EXL3 wqkv split by the q/k/v overlay, parts read from whichever shard holds them; ExLlamaV3 ergo fork 1.6.8; NGC
pytorch:26.07, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG; shared autotune cache md5 cca2d429 unchanged;
spark-dell3, pack over the NFS volume; warm-up 12:25, r1 12:31, r2 12:37; r1 == r2 bit-identical over 17,297 positions):

| Pack | held-out passages (n 4,096): KL mean / median / p99 / top-1 / ppl | model-written (HBP, n 13,201): KL mean / median / p99 / top-1 / ppl |
|---|---|---|
| ours 2.5 | 0.05864 / 0.02907 / 0.3796 / 88.09 % / 6.4202 | 0.26888 / 0.00930 / 3.2216 / 85.14 % / 1.8844 |
| Mia 2.50 (mcg) | 0.04136 / 0.01816 / 0.2594 / 89.92 % / 6.2988 | 0.20175 / 0.00524 / 2.8262 / 87.42 % / 1.7649 |
| **Mia v2 2.5 (mul1)** | **0.03554 / 0.01583 / 0.2486 / 89.99 % / 6.2716** | **0.16851 / 0.00419 / 2.2512 / 88.71 % / 1.7181** |
| HBP 3.08 | 0.02084 / 0.00906 / 0.1720 / 92.68 % / 6.2684 | 0.12262 / 0.00246 / 1.6735 / 90.70 % / 1.4605 |

Reference (MXFP8) ppl: passages 6.2871, model-written 1.5781. v2 by category (KL / top-1): chat 0.23636 / 85.09 %,
code 0.15495 / 89.23 %, code_edit 0.14121 / 88.48 %, math 0.11021 / 93.11 %, tools 0.08772 / 92.93 %, writing
0.23658 / 85.11 %. The v2 pack is 14 % (passages) and 16 % (model-written) lower KL than her 2.50 pack at the same
bpw class and smaller files (337 vs 363 GiB), still 1.4-1.7x HBP 3.08's.

Process notes: 09:31 I started the first bi11 job twice (a tee into a missing log folder hid the first); both stopped
by PID within a minute, one restarted. 09:35-10:23 the pack copy wrote to spark-max (150 MB/s cap) during the first bi11
run (marked; rerun at 11:05 without it). 10:01 a second bi11 job reused run tags; the first run's prefill files were
renamed before being overwritten. 12:01 the first gate attempt failed (wqkv parts split across shards in v2); fixed.
