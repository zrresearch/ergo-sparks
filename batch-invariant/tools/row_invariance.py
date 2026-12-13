#!/usr/bin/env python3
"""Row-invariance unit test for spark-ergo kernels (single GPU, decode regime 1..64 rows and a prefill sweep).

A row is batch-invariant when its output bytes are the same whether it is computed alone (M = 1) or at any
position inside a batch of M rows whose other rows are random. For every kernel below and every M in the sweep,
the target row is placed first, last and in the middle of a batch of random neighbors (fresh neighbors per trial)
and its output is byte-compared with the lone result. A repeat of the lone call checks plain run-to-run
determinism first. A negative control (a batch-mean subtraction, which is batch-dependent by construction) must
fail, or the harness is not able to see a failure.

Runs inside the spark-ergo image (PYTHONPATH has /opt/spark-ergo); env flags select the paths exactly as the server
would. Real EXL3 expert weights come from one rank shard (--shard DIR --layer L); dense weights are random with
the real shapes (row invariance does not depend on the values; scales are realistic).

  row_invariance.py --shard /model --layer 2 [--only NAME,...] [--rows 1,2,...] [--json OUT]
"""
import argparse, json, os, sys, time, glob
import torch

torch.backends.cuda.matmul.allow_tf32 = False
DEV = torch.device("cuda")
DECODE_ROWS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 40, 48, 56, 63, 64]
PREFILL_ROWS = [65, 96, 128, 200, 256, 257, 512, 1024]


def row_test(name, make_input, fn, rows, trials=3, seed=1234, out_row=lambda out, i: out[i]):
    """make_input(M, gen) -> batch tensor(s) of M rows (row 0 = the target, others random); fn(batch) -> output.
    Returns a dict with the first failing M and position."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    target = make_input(1, g)
    lone = fn(target)
    lone_bytes = out_row(lone, 0).contiguous().view(torch.uint8).cpu()
    again = out_row(fn(target), 0).contiguous().view(torch.uint8).cpu()
    res = {"name": name, "repeatable": bool(torch.equal(lone_bytes, again)), "fails": [], "checked": 0}
    for m in rows:
        if m == 1:
            continue
        for t in range(trials):
            batch = make_input(m, g)
            for pos in sorted({0, m - 1, m // 2}):
                b = place(batch, target, pos)
                out = fn(b)
                ob = out_row(out, pos).contiguous().view(torch.uint8).cpu()
                res["checked"] += 1
                if not torch.equal(ob, lone_bytes):
                    a = out_row(lone, 0).float().flatten(); c = out_row(out, pos).float().flatten()
                    nz = (a != c).nonzero()
                    res["fails"].append({"M": m, "pos": pos, "trial": t, "n_diff": int(nz.numel()),
                                         "max_abs": float((a - c).abs().max())})
    res["ok"] = res["repeatable"] and not res["fails"]
    first = res["fails"][0] if res["fails"] else None
    print(f"{name:42s} repeatable={res['repeatable']!s:5s} checked={res['checked']:4d} "
          f"{'PASS' if res['ok'] else 'FAIL'}"
          + (f"  first fail M={first['M']} pos={first['pos']} diff_elems={first['n_diff']} max_abs={first['max_abs']:.3g}"
             f"  failing M: {sorted({f['M'] for f in res['fails']})}" if first else ""), flush=True)
    return res


def place(batch, target, pos):
    """Copy batch with the target's row 0 written at row pos (works on tensors or tuples of tensors)."""
    if isinstance(batch, tuple):
        return tuple(place(b, t, pos) for b, t in zip(batch, target))
    b = batch.clone()
    b[pos] = target[0]
    return b


def rand_rows(m, g, k, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(m, k, generator=g) * scale).to(dtype).to(DEV)


# ---------------------------------------------------------------- kernels under test
def dense_fp8(n, k, gemv_max_m, scaled_mm_mode="0"):
    from spark_ergo.vllm_plugin.ergo_exl3_quant import fp8_per_token_linear_method_cls
    cls = fp8_per_token_linear_method_cls()
    meth = cls.__new__(cls)  # skip vLLM's online-method __init__ (needs a live vLLM config); apply() only reads these
    meth.scaled_mm_mode, meth.gemv_max_m = scaled_mm_mode, gemv_max_m
    layer = torch.nn.Module()
    g = torch.Generator(device="cpu").manual_seed(7)
    layer.weight = torch.nn.Parameter((torch.randn(n, k, generator=g) * 0.02).to(torch.bfloat16).to(DEV),
                                      requires_grad=False)
    meth.process_weights_after_loading(layer)
    return lambda x: meth.apply(layer, x)


def load_layer_experts(shard, layer):
    from safetensors import safe_open
    want = f"model.layers.{layer}.mlp.experts."
    t = {}
    for f in sorted(glob.glob(os.path.join(shard, "model-experts-*.safetensors"))):
        with safe_open(f, "pt", device="cpu") as h:
            ks = [k for k in h.keys() if k.startswith(want)]
            if not ks:
                continue
            for k in ks:
                t[k] = h.get_tensor(k)
        break
    if not t:
        raise SystemExit(f"no experts for layer {layer} in {shard}")
    n = 1 + max(int(k[len(want):].split(".")[0]) for k in t)
    st = lambda p, q: torch.stack([t[f"{want}{e}.{p}.{q}"] for e in range(n)]).to(DEV)
    w = {f"{p}_{q}": st(p, q) for p in ("up_proj", "down_proj") for q in ("trellis", "suh", "svh")}
    w["mcg"] = int(t[f"{want}0.up_proj.mcg"]) if f"{want}0.up_proj.mcg" in t else 0
    return n, w


def moe_decode(shard, layer, top_k=8):
    from spark_ergo.vllm_plugin.kernels import build_mgemm_ptr_tables, build_mixedk_bit_tables, prepare_safe_moe_up_svh
    from spark_ergo.vllm_plugin.decode_moe_sm121 import decode_moe_sm121
    from spark_ergo.vllm_plugin.kernels import bits_from_trellis_shape
    n, w = load_layer_experts(shard, layer)
    k_up = bits_from_trellis_shape(tuple(w["up_proj_trellis"][0].shape))
    k_down = bits_from_trellis_shape(tuple(w["down_proj_trellis"][0].shape))
    safe_up_svh, inv = prepare_safe_moe_up_svh(w["up_proj_svh"], w["down_proj_suh"])
    up_ptrs = build_mgemm_ptr_tables(w["up_proj_trellis"], w["up_proj_suh"], safe_up_svh)
    down_ptrs = build_mgemm_ptr_tables(w["down_proj_trellis"], w["down_proj_suh"], w["down_proj_svh"])
    bits = build_mixedk_bit_tables(w["up_proj_trellis"], k_up, k_down)
    inter = w["up_proj_trellis"].shape[2] * 16
    hidden = w["up_proj_trellis"].shape[1] * 16
    keep = (w, safe_up_svh)  # keep the pointed-to storage alive
    mul1 = False  # Mia's pack is MCG

    def fn(batch):
        x, ids = batch
        _ = keep
        return decode_moe_sm121(x, ids, up_ptrs, down_ptrs, bits, inter, mul1, inv)

    def make(m, g):
        x = rand_rows(m, g, hidden, 1.0)
        ids = torch.stack([torch.randperm(n, generator=g)[:top_k] for _ in range(m)]).to(torch.int32).to(DEV)
        return (x, ids)
    return make, fn, (n, hidden, inter, k_up, k_down)


def combine_ops(hidden=8192, top_k=8, experts=256):
    from spark_ergo.vllm_plugin.kernels import ergo_expert_rmsnorm_combine
    from spark_ergo.vllm_plugin.expert_norm_triton import fused_shared_and_routed_rmsnorm_combine
    g = torch.Generator(device="cpu").manual_seed(11)
    ens = (1 + 0.1 * torch.randn(experts, hidden, generator=g)).to(torch.bfloat16).to(DEV)
    sns = (1 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16).to(DEV)

    def make(m, gg):
        routes = (torch.randn(m, 1 + top_k, hidden, generator=gg) * 0.5).to(torch.bfloat16).to(DEV)
        ids = torch.stack([torch.randperm(experts, generator=gg)[:top_k] for _ in range(m)]).to(torch.int64).to(DEV)
        wts = torch.rand(m, top_k, generator=gg).to(torch.float32).to(DEV)
        return (routes, ids, wts)

    def ar_path(b):
        routes, ids, wts = b
        routed = ergo_expert_rmsnorm_combine(routes[:, 1:, :], ens, ids, wts, eps=1e-6, out_dtype=torch.bfloat16)
        s = routes[:, 0, :].float()
        s = s * torch.rsqrt(s.square().mean(-1, keepdim=True) + 1e-6) * sns.float()
        return (routed.float() + s.to(torch.bfloat16).float()).to(torch.bfloat16)

    def rs_path(b):
        routes, ids, wts = b
        return fused_shared_and_routed_rmsnorm_combine(routes.contiguous(), ids, wts, ens, sns, 1e-6)
    return make, ar_path, rs_path


def router_mm(hidden=8192, experts=256):
    g = torch.Generator(device="cpu").manual_seed(5)
    gk = (torch.randn(experts, hidden, generator=g) * 0.02).to(torch.bfloat16).to(DEV)
    return lambda x: torch.mm(x, gk.t(), out_dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="/model"); ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--only", default=""); ap.add_argument("--json", default="")
    ap.add_argument("--prefill", action="store_true", help="also sweep prefill row counts (65..1024)")
    a = ap.parse_args()
    rows = DECODE_ROWS + (PREFILL_ROWS if a.prefill else [])
    only = set(x for x in a.only.split(",") if x)
    want = lambda n: not only or n in only
    results = []
    print(f"# row_invariance {time.strftime('%F %T')} torch {torch.__version__} rows {rows}")
    print("# env: " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith(("SPARK_ERGO", "VLLM_BATCH"))))
    # negative control
    if want("negative_control"):
        results.append(row_test("negative_control (x - batch mean)", lambda m, g: rand_rows(m, g, 4096),
                                lambda x: x - x.float().mean(0, keepdim=True).to(x.dtype), rows))
    gemv = int(os.environ.get("SPARK_ERGO_SM121_FP8_GEMV_MAX_M", "16"))
    for nm, (n, k) in {"wqkv": (2048 + 2 * 256, 8192), "wo": (8192, 2048), "shared_up": (2048, 8192),
                       "shared_down": (8192, 2048), "dense_up": (8192, 8192)}.items():
        if want(f"dense_{nm}"):
            results.append(row_test(f"dense_{nm} fp8 apply (gemv_max_m={gemv})", lambda m, g, k=k: rand_rows(m, g, k),
                                    dense_fp8(n, k, gemv), rows))
    for gm in (0, 16):
        if want(f"dense_gemv{gm}"):
            results.append(row_test(f"dense_wo fp8 apply (gemv_max_m={gm})", lambda m, g: rand_rows(m, g, 2048),
                                    dense_fp8(8192, 2048, gm), rows))
    if want("lm_head"):
        from spark_ergo.vllm_plugin.dspark_exl3_model import _DSparkFP8LinearMethod
        gg = torch.Generator(device="cpu").manual_seed(9)
        qw = torch.randint(-127, 128, (65536, 8192), generator=gg, dtype=torch.int8).to(DEV)
        sc = (torch.rand(65536, generator=gg) * 1e-3 + 1e-4).float().to(DEV)
        head = _DSparkFP8LinearMethod(qw.t(), sc.reshape(1, -1), out_dtype=torch.float16, w8a16_only=True, is_int8=True)
        results.append(row_test(f"lm_head int8 (INT8_MM={os.environ.get('SPARK_ERGO_SM121_INT8_MM')})",
                                lambda m, g: rand_rows(m, g, 8192), lambda x: head.apply(None, x), rows))
    if want("lm_head_mm"):
        # candidate BI LM head: the single-pass INT8 tensor-core kernel for every M in 1..64 (no GEMV below 17)
        from spark_ergo.vllm_plugin.int8_mm_sm121 import int8_mm_sm121
        from spark_ergo.vllm_plugin.fp8_gemv_sm121 import int8_gemv_sm121
        gg = torch.Generator(device="cpu").manual_seed(9)
        qw = torch.randint(-127, 128, (65536, 8192), generator=gg, dtype=torch.int8).to(DEV)
        sc = (torch.rand(65536, generator=gg) * 1e-3 + 1e-4).float().to(DEV).reshape(1, -1)
        w_t = qw.t()
        mm = lambda x: int8_mm_sm121(x.contiguous(), w_t, sc, bias=None, out_dtype=torch.float16)
        results.append(row_test("lm_head int8_mm for all M (candidate)", lambda m, g: rand_rows(m, g, 8192), mm,
                                [r for r in rows if r <= 64]))
        def gemv_sliced(x):
            out = torch.empty((x.shape[0], 65536), dtype=torch.float16, device=DEV)
            for i in range(0, x.shape[0], 16):
                int8_gemv_sm121(x[i:i + 16].contiguous(), w_t, sc, bias=None, out=out[i:i + 16])
            return out
        print("# lm_head time per call (us), median of 50, warm: M  gemv-16-slices  int8_mm", flush=True)
        for m in (1, 2, 4, 8, 16, 24, 32, 40, 48, 64):
            x = rand_rows(m, torch.Generator(device="cpu").manual_seed(m), 8192)
            row = []
            for f in (gemv_sliced, mm):
                for _ in range(5): f(x)
                ts = []
                for _ in range(50):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(); f(x); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1000)
                row.append(sorted(ts)[25])
            print(f"#   M={m:2d}  {row[0]:8.1f}  {row[1]:8.1f}", flush=True)
    if want("dense_time"):
        # kernel-level cost of BI piece 1: served path (GEMV <= 8 rows, else W8A8 CUTLASS) vs 16-row GEMV slices
        print("# dense time per call (us), median of 50, warm: shape M  served(gemv_max_m=8)  bi-16-row-slices  cutlass-all(gemv_max_m=0)", flush=True)
        for nm, (n, k) in {"wqkv": (2048 + 2 * 256, 8192), "wo": (8192, 2048), "shared_up": (2048, 8192),
                           "shared_down": (8192, 2048)}.items():
            f8, f0 = dense_fp8(n, k, 8), dense_fp8(n, k, 0)
            for m in (1, 8, 9, 16, 24, 32, 40, 64):
                x = rand_rows(m, torch.Generator(device="cpu").manual_seed(m), k)
                row = []
                for bi, f in (("0", f8), ("64", f8), ("0", f0)):
                    os.environ["SPARK_ERGO_BI_DENSE_GEMV_ROWS"] = bi
                    for _ in range(5): f(x)
                    ts = []
                    for _ in range(50):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record(); f(x); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1000)
                    row.append(sorted(ts)[25])
                print(f"#   {nm:11s} M={m:2d}  {row[0]:8.1f}  {row[1]:8.1f}  {row[2]:8.1f}", flush=True)
        os.environ.pop("SPARK_ERGO_BI_DENSE_GEMV_ROWS", None)
    if want("router_bi2"):
        # candidate BI router (SPARK_ERGO_BI_ROUTER=2): fixed split-K Triton kernel, plus kernel time vs the others
        from spark_ergo.vllm_plugin.bi_router import router_logits
        from vllm.model_executor.determinism.batch_invariant import matmul_persistent
        g = torch.Generator(device="cpu").manual_seed(5)
        gk = (torch.randn(256, 8192, generator=g) * 0.02).to(torch.bfloat16).to(DEV).contiguous()
        gk_t = gk.t().contiguous()
        results.append(row_test("router split-K Triton (BI_ROUTER=2)", lambda m, g: rand_rows(m, g, 8192),
                                lambda x: router_logits(x.contiguous(), gk), [r for r in rows if r <= 64]))
        fs = (("torch.mm", lambda x: torch.mm(x, gk.t(), out_dtype=torch.float32)),
              ("persistent", lambda x: matmul_persistent(x.contiguous(), gk_t, out_dtype=torch.float32)),
              ("splitK", lambda x: router_logits(x.contiguous(), gk)))
        print("# router time per call (us), median of 50, warm: M  " + "  ".join(n for n, _ in fs), flush=True)
        for m in (1, 4, 8, 16, 32, 40, 64):
            x = rand_rows(m, torch.Generator(device="cpu").manual_seed(m), 8192)
            row = []
            for _, f in fs:
                for _ in range(5): f(x)
                ts = []
                for _ in range(50):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(); f(x); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1000)
                row.append(sorted(ts)[25])
            print(f"#   M={m:2d}  " + "  ".join(f"{t:8.1f}" for t in row), flush=True)
    if want("router_mm_bi"):
        from vllm.model_executor.determinism.batch_invariant import enable_batch_invariant_mode
        enable_batch_invariant_mode()
        results.append(row_test("router torch.mm fp32 out, vLLM BI mode", lambda m, g: rand_rows(m, g, 8192), router_mm(), rows))
    if want("router_variants"):
        from vllm.model_executor.determinism.batch_invariant import enable_batch_invariant_mode, matmul_persistent
        g = torch.Generator(device="cpu").manual_seed(5)
        gk = (torch.randn(256, 8192, generator=g) * 0.02).to(torch.bfloat16).to(DEV)
        gkf = gk.float().t().contiguous()
        results.append(row_test("router fp32 x fp32 torch.mm (no BI)", lambda m, g: rand_rows(m, g, 8192),
                                lambda x: torch.mm(x.float(), gkf), rows))
        results.append(row_test("router matmul_persistent bf16->fp32?", lambda m, g: rand_rows(m, g, 8192),
                                lambda x: matmul_persistent(x.float(), gkf), rows))
    if want("router_bi_patch"):
        # the patched decode router (SPARK_ERGO_BI_ROUTER=1): matmul_persistent bf16 in, fp32 out
        from vllm.model_executor.determinism.batch_invariant import matmul_persistent
        g = torch.Generator(device="cpu").manual_seed(5)
        gk_t = (torch.randn(256, 8192, generator=g) * 0.02).to(torch.bfloat16).to(DEV).t().contiguous()
        results.append(row_test("router matmul_persistent bf16 -> fp32 (patch)", lambda m, g: rand_rows(m, g, 8192),
                                lambda x: matmul_persistent(x.contiguous(), gk_t, out_dtype=torch.float32), rows))
    if want("router_mm"):
        results.append(row_test("router torch.mm fp32 out", lambda m, g: rand_rows(m, g, 8192), router_mm(), rows))
    if want("moe_decode"):
        make, fn, info = moe_decode(a.shard, a.layer)
        mrows = [r for r in rows if r <= 64]
        print(f"# moe layer {a.layer}: experts {info[0]} hidden {info[1]} inter_local {info[2]} bits up {info[3]} down {info[4]}")
        results.append(row_test("moe decode_moe_sm121 (routes)", make, fn, mrows))
    if want("combine"):
        make, ar, rs = combine_ops()
        results.append(row_test("combine AR path (ergo_expert_rmsnorm_combine)", make, ar, rows))
        results.append(row_test("combine RS path (fused triton)", make, rs, rows))
        # cross-path: same row through both paths
        g = torch.Generator(device="cpu").manual_seed(3); b = make(1, g)
        same = torch.equal(ar(b).view(torch.uint8), rs(b).view(torch.uint8))
        print(f"{'combine AR vs RS on the same row':42s} {'SAME' if same else 'DIFFER'}", flush=True)
        results.append({"name": "combine AR vs RS same row", "ok": same})
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__" and os.environ.get("RI_ATTN") != "1":
    main()


# ---------------------------------------------------------------- attention (decode / verify)
def attention_test(window, target_len, target_q, trials=4, seed=99, segs_rule="served", thr3d=64,
                   name=None, neighbor_q=(1, 8), maxtok=64, full=False):
    """Paged FP8-KV GQA attention through spark-ergo's patched vLLM unified_attention, as the TRITON_ATTN backend
    calls it at decode. Target sequence alone vs inside batches of other sequences; compares the target's rows."""
    import triton
    from vllm.v1.attention.ops import triton_unified_attention as tua
    from spark_ergo.vllm_plugin import triton_attn_sm121 as ta
    fp8 = torch.float8_e4m3fn
    HQ, HK, D, BS = 16, 2, 128, 64
    g = torch.Generator(device="cpu").manual_seed(seed)
    nblocks = 4096
    kc = (torch.randn(nblocks, BS, HK, D, generator=g) * 0.5).to(fp8).to(DEV)
    vc = (torch.randn(nblocks, BS, HK, D, generator=g) * 0.5).to(fp8).to(DEV)
    sinks = (torch.randn(HQ, generator=g)).float().to(DEV)
    maxsegs = 32  # maxtok = segment-buffer rows (the server sizes it max_num_seqs x max verify query length)
    so = torch.empty(maxtok, HQ, maxsegs, 128, dtype=torch.float32, device=DEV)
    sm = torch.empty(maxtok, HQ, maxsegs, dtype=torch.float32, device=DEV)
    se = torch.empty(maxtok, HQ, maxsegs, dtype=torch.float32, device=DEV)
    one = torch.ones(1, dtype=torch.float32, device=DEV)
    win = (-1, -1) if window <= 0 else (window - 1, 0)

    def seq(length, qlen, gg):
        nb = (length + BS - 1) // BS
        blocks = torch.randperm(nblocks, generator=gg)[:nb]
        q = (torch.randn(qlen, HQ, D, generator=gg)).to(torch.bfloat16)
        return {"len": length, "q": q, "blocks": blocks}

    def run(seqs):
        n = len(seqs)
        q = torch.cat([s["q"] for s in seqs]).to(DEV)
        qlens = [s["q"].shape[0] for s in seqs]
        cu = torch.tensor([0] + list(torch.tensor(qlens).cumsum(0)), dtype=torch.int32, device=DEV)
        lens = torch.tensor([s["len"] for s in seqs], dtype=torch.int32, device=DEV)
        mb = max(len(s["blocks"]) for s in seqs)
        bt = torch.zeros(n, mb, dtype=torch.int32)
        for i, s in enumerate(seqs):
            bt[i, :len(s["blocks"])] = s["blocks"]
        bt = bt.to(DEV)
        ntok = q.shape[0]
        if segs_rule == "served":
            segs = 32 if (n <= 2 or ntok <= 9) else 16
        else:
            segs = int(segs_rule)
        out = torch.empty_like(q)
        ta._sm121_fast_unified_attention(
            tua.unified_attention, q=q, k=kc, v=vc, out=out, cu_seqlens_q=cu, max_seqlen_q=max(qlens),
            seqused_k=lens, max_seqlen_k=int(lens.max()), softmax_scale=D ** -0.5, causal=True, window_size=win,
            block_table=bt, softcap=0.0, q_descale=None, k_descale=one.expand(n, HK), v_descale=one.expand(n, HK),
            seq_threshold_3D=thr3d, num_par_softmax_segments=segs, softmax_segm_output=so[:, :, :segs].contiguous() if False else so,
            softmax_segm_max=sm, softmax_segm_expsum=se, sinks=sinks, kv_quant_mode=tua.KVQuantMode.FP8_PER_TENSOR)
        return out, cu

    tgt = seq(target_len, target_q, g)
    lone, _ = run([tgt])
    lone_b = lone.view(torch.uint8).cpu()
    again, _ = run([tgt])
    res = {"name": name, "repeatable": bool(torch.equal(lone_b, again.view(torch.uint8).cpu())), "fails": [], "checked": 0}
    plans = [(nn, None) for nn in (1, 2, 3, 4, 5, 7)]
    if full:  # the server's maximum: 8 sequences, every neighbor at the full verify length (8 rows)
        plans += [(7, 8)] * 3 + [(7, 1)] * 2
    for nn, fixed_q in plans:
        for t in range(trials):
            others = [seq(int(torch.randint(64, 9000, (1,), generator=g)),
                          fixed_q if fixed_q else int(neighbor_q[int(torch.randint(len(neighbor_q), (1,), generator=g))]), g)
                      for _ in range(nn)]
            if sum(o["q"].shape[0] for o in others) + target_q > 64:
                continue
            for pos in sorted({0, nn, nn // 2}):
                seqs = others[:pos] + [tgt] + others[pos:]
                out, cu = run(seqs)
                rows = out[int(cu[pos]):int(cu[pos + 1])].contiguous().view(torch.uint8).cpu()
                res["checked"] += 1
                if not torch.equal(rows, lone_b):
                    d = (out[int(cu[pos]):int(cu[pos + 1])].float() - lone.float()).abs()
                    res["fails"].append({"seqs": nn + 1, "rows": int(cu[-1]), "pos": pos, "max_abs": float(d.max())})
    res["ok"] = res["repeatable"] and not res["fails"]
    f0 = res["fails"][0] if res["fails"] else None
    print(f"{name:42s} repeatable={res['repeatable']!s:5s} checked={res['checked']:4d} {'PASS' if res['ok'] else 'FAIL'}"
          + (f"  first fail seqs={f0['seqs']} rows={f0['rows']} max_abs={f0['max_abs']:.3g} n_fail={len(res['fails'])}" if f0 else ""),
          flush=True)
    return res


def attention_suite(segs_rule="served", thr3d=64):
    out = []
    maxtok = int(os.environ.get("RI_MAXTOK", "64"))
    for window, L in ((0, 5000), (0, 700), (512, 5000), (512, 300)):
        for tq in (1, 8):
            kind = "global" if window <= 0 else f"sw{window}"
            out.append(attention_test(window, L, tq, segs_rule=segs_rule, thr3d=thr3d, maxtok=maxtok, full=True,
                                      name=f"attn {kind} L={L} q={tq} segs={segs_rule} buf={maxtok}"))
    if os.environ.get("RI_NODRAFT_BUF") == "1":
        # no-draft server before the fix: buffers of 8 rows; 8 sequences x 2 rows (the warm-up shape) or more
        try:
            out.append(attention_test(0, 5000, 1, segs_rule=segs_rule, thr3d=thr3d, maxtok=8, neighbor_q=(1, 2),
                                      name="attn global q=1, buffers of 8 rows (no-draft sizing)"))
        except RuntimeError as e:
            print(f"{'attn global q=1, buffers of 8 rows (no-draft sizing)':42s} RAISES (fail closed): {str(e)[:120]}", flush=True)
    return out


if __name__ == "__main__" and os.environ.get("RI_ATTN") == "1":
    print(f"# attention suite {time.strftime('%F %T')}")
    for rule, thr in ((os.environ.get("RI_SEGS", "served"), int(os.environ.get("RI_THR3D", "64"))),):
        attention_suite(rule, thr)
