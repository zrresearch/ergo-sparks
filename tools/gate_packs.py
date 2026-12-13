#!/usr/bin/env python3
"""One fidelity gate for every Ergo EXL3 pack: ours, HawkBearPig's (layout ergoq-1) and Mia-AiLab's (routed experts
only, mcg, BF16 rest), scored with our ExLlamaV3 `ergo` fork against our MXFP8 reference (ergo_ref.py --all-logits).

The reference is Amazon's MXFP8 release run through ergo_ref.py, NOT BF16.

  gate_packs.py --model DIR --layout ours|ergoq1|mia|miav2 --ref REF.pt [--ref REF2.pt ...] --out OUT.pt [--overlay DIR]

Layouts (tensor names are mapped in the loader's tables; no weight is changed):
  ours    zrresearch-Ergo-exl3-2.5bpw as converted (routed up carries the 1/4 fold, router stored (out, in) in FP16)
  ergoq1  HawkBearPig/Ergo-EXL3-*: one file per layer, experts as feed_forward.{up,down}_proj.<e>, attention as one
          EXL3 wqkv. The wqkv is split into q/k/v EXL3 tensors by output tiles (128-aligned, so the blockwise
          Hadamard on the output side is untouched; suh is shared): written once to --overlay (exact slices)
  mia     Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks: experts as model.layers.N.mlp.experts.E.*, everything else BF16 in
          Amazon's names and orientation (router and shared expert stored (in, out))
  miav2   Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw (2026-12-13, ExLlamaV3 1.7.1, mul1, out_scales always): everything EXL3
          except embeddings/norms/router (Ergo names, attention as one wqkv: split by the same overlay as ergoq1, from
          whichever shard holds it), experts as model.layers.N.mlp.experts.E.* (renamed as for mia), router (in, out)
For ergoq1, mia and miav2 the routed up projection has no 1/4 fold, so relu2(u) of layer 5 would overflow the FP16 input of
the down projection (76,300 > 65,504 on our reference). The harness computes relu2(u / 4) = relu2(u) / 16 instead:
a power-of-two scale ahead of the per-expert output RMSNorm, which removes it (eps 1e-12).

Each --ref file holds "ids" and FP32 "logits" (and optionally "meta": per sequence {name, category, score_from}:
positions before score_from are context only, e.g. the prompt of a chat turn). KL(ref || pack) over the full
vocabulary at every scored position predicting the next token; top-1 agreement; next-token ppl of both.
Per-position arrays go to --out so two runs can be compared bit for bit (the determinism check).
"""
import argparse, json, os, re

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3 import Config, Model
from exllamav3.modules import TransformerBlock, BlockSparseMLP

HBP_EXPERT = re.compile(r"^layers\.(\d+)\.feed_forward\.(up_proj|down_proj)\.(\d+)\.(trellis|suh|svh|mul1)$")
MIA_EXPERT = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(up_proj|down_proj)\.(trellis|suh|svh|mcg|mul1)$")


def make_overlay(model_dir, out_dir, q_rows, kv_rows, file_of=None):
    """Split every layer's EXL3 wqkv into q_proj/k_proj/v_proj (output tile ranges; exact).
    file_of: optional {layer: shard file} (miav2: wqkv lives in ordinary shards, not layer-N files)"""
    os.makedirs(out_dir, exist_ok=True)
    if file_of is None:
        file_of = {int(m.group(1)): fn for fn in sorted(os.listdir(model_dir))
                   if (m := re.match(r"layer-(\d+)\.safetensors$", fn))}
    for i, fn in sorted(file_of.items()):
        dst = os.path.join(out_dir, f"qkv-{i}.safetensors")
        if os.path.exists(dst):
            continue
        p = f"layers.{i}.attention.wqkv"
        parts = []
        for s in ("trellis", "suh", "svh", "mul1"):  # miav2: a tensor's parts can sit in different shards
            f_s = fn[s] if isinstance(fn, dict) else fn
            with safe_open(os.path.join(model_dir, f_s), framework="pt") as f:
                parts.append(f.get_tensor(f"{p}.{s}"))
        tr, suh, svh, mk = parts
        assert tr.shape[1] * 16 == q_rows + 2 * kv_rows and svh.numel() == q_rows + 2 * kv_rows, (tr.shape, svh.shape)
        out, r0 = {}, 0
        for name, n in (("q_proj", q_rows), ("k_proj", kv_rows), ("v_proj", kv_rows)):
            assert r0 % 128 == 0 and n % 128 == 0
            k = f"layers.{i}.attention.{name}"
            out[f"{k}.trellis"] = tr[:, r0 // 16:(r0 + n) // 16].contiguous()
            out[f"{k}.suh"] = suh.clone()
            out[f"{k}.svh"] = svh[r0:r0 + n].contiguous()
            out[f"{k}.mul1"] = mk.clone()
            r0 += n
        save_file(out, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    print(f"overlay {out_dir}: {len(os.listdir(out_dir))} files", flush=True)


def remap(stc, fn):
    """Rename tensor keys in the loader's headers and file map (data offsets unchanged)."""
    n = 0
    for f, h in stc.file_headers.items():
        for k in [k for k in h if k not in ("__metadata__", "_header_offset")]:
            nk = fn(k)
            if nk != k:
                assert nk not in h, nk
                h[nk] = h.pop(k)
                n += 1
    stc.tensor_file_map = {k: f for f, h in stc.file_headers.items() for k in h
                           if k not in ("__metadata__", "_header_offset")}
    stc.__dict__.pop("_get_tensor_file_map_trie", None)
    return n


def hbp_name(k):
    m = HBP_EXPERT.match(k)
    if m:
        return f"layers.{m.group(1)}.feed_forward.experts.{m.group(3)}.{m.group(2)}.{m.group(4)}"
    if ".attention.wqkv." in k:
        return "_unused." + k  # replaced by the overlay's q/k/v
    return k


def mia_name(k):
    m = MIA_EXPERT.match(k)
    if m:
        return f"layers.{m.group(1)}.feed_forward.experts.{m.group(2)}.{m.group(3)}.{m.group(4)}"
    return k


def miav2_name(k):
    m = MIA_EXPERT.match(k)
    if m:
        return f"layers.{m.group(1)}.feed_forward.experts.{m.group(2)}.{m.group(3)}.{m.group(4)}"
    if ".attention.wqkv." in k:
        return "_unused." + k  # replaced by the overlay's q/k/v
    return k


def load_refs(paths):
    seqs = []
    for p in paths:
        r = torch.load(p)
        meta = r.get("meta") or [{"name": f"{os.path.basename(p)}#{i}", "category": "passage", "score_from": 0}
                                 for i in range(len(r["ids"]))]
        lfs = r.get("logits_from") or [0] * len(r["ids"])
        for ids, lg, m, lf in zip(r["ids"], r["logits"], meta, lfs):
            seqs.append({"ids": ids, "logits": lg, "logits_from": lf, **m})
        del r
    return seqs


@torch.inference_mode()
def main():
    # Run-to-run identical numbers: index_add_ (the per-expert accumulation) is atomic on CUDA unless deterministic
    # algorithms are on; cuBLAS needs a fixed workspace (CUBLAS_WORKSPACE_CONFIG, set by gate-run.sh)
    torch.use_deterministic_algorithms(True, warn_only=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layout", required=True, choices=("ours", "ergoq1", "mia", "miav2"))
    ap.add_argument("--ref", required=True, action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overlay", help="ergoq1: directory for the split q/k/v tensors (made on first use)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    seqs = load_refs(a.ref)
    max_len = max(len(s["ids"]) for s in seqs)

    config = Config.from_directory(a.model)
    stc = config.stc
    if a.layout == "ergoq1":
        assert a.overlay, "--overlay is required for ergoq1"
        make_overlay(a.model, a.overlay, config.num_q_heads * config.head_dim, config.num_kv_heads * config.head_dim)
        print("renamed", remap(stc, hbp_name))
        stc.add_tensor_files(a.overlay)
        stc.__dict__.pop("_get_tensor_file_map_trie", None)
        stc.tensor_transposes = ("feed_forward.gate_kernel.weight",)
    elif a.layout == "miav2":
        assert a.overlay, "--overlay is required for miav2"
        idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
        file_of = {}
        for k, f in idx.items():
            m = re.match(r"^layers\.(\d+)\.attention\.wqkv\.(trellis|suh|svh|mul1)$", k)
            if m:
                file_of.setdefault(int(m.group(1)), {})[m.group(2)] = f
        make_overlay(a.model, a.overlay, config.num_q_heads * config.head_dim, config.num_kv_heads * config.head_dim, file_of)
        print("renamed", remap(stc, miav2_name))
        stc.add_tensor_files(a.overlay)
        stc.__dict__.pop("_get_tensor_file_map_trie", None)
        stc.tensor_transposes = ("feed_forward.gate_kernel.weight",)
    elif a.layout == "mia":
        print("renamed", remap(stc, mia_name))
        stc.tensor_transposes = ("feed_forward.gate_kernel.weight", "feed_forward.shared_up_proj.weight",
                                 "feed_forward.shared_down_proj.weight")
    config.override_dynamic_seq_len(max(2048, (max_len + 255) // 256 * 256))
    model = Model.from_config(config)

    if a.layout != "ours":
        n = 0
        for m in model.modules:
            if isinstance(m, TransformerBlock) and isinstance(m.mlp, BlockSparseMLP):
                assert m.mlp.expert_out_norm_key, "the u/4 trick needs the per-expert output norm"
                m.mlp.gateless_act = lambda x: torch.square(F.relu(x * 0.25))
                n += 1
        print(f"relu2(u/4) in {n} MoE blocks", flush=True)

    states = [torch.tensor([s["ids"]], dtype=torch.long) for s in seqs]
    params = [{} for _ in states]
    for b in range(len(states)):
        states[b] = model.prepare_inputs(states[b], params[b])
    head_idx = len(model.fwd_modules) - 1
    res = {k: [] for k in ("kl", "top1", "nll_ref", "nll_model", "seq")}
    layer = -1
    for mi, (module, _, _) in enumerate(model.fwd_modules):
        is_block = isinstance(module, TransformerBlock)
        stc.begin_deferred_load()
        module.load(dev)
        stc.end_deferred_load()
        for b, s in enumerate(seqs):
            states[b] = module.forward(states[b], params[b])
            if mi == head_idx:
                score(s, states[b], dev, res, b)
                states[b] = None
        module.unload()
        torch.cuda.empty_cache()
        if is_block:
            layer += 1
            bad = sum(int((~torch.isfinite(x)).sum()) for x in states)
            print(f"layer {layer}: nonfinite {bad}", flush=True)
            assert bad == 0, "non-finite hidden state"
    out = {k: torch.cat(v) for k, v in res.items()}
    out["meta"] = [{k: s[k] for k in ("name", "category", "score_from")} | {"len": len(s["ids"])} for s in seqs]
    out["args"] = vars(a)
    torch.save(out, a.out)
    summary(out)


def score(s, logits, dev, res, b):
    m = logits.reshape(-1, logits.shape[-1]).float()
    lo = max(s["score_from"] - 1, 0)  # position p predicts token p + 1: score predictions of scored tokens only
    lf = s["logits_from"]  # the reference keeps logits from this position on
    assert lf <= lo
    r = s["logits"][lo - lf:].to(dev).float()
    v = min(m.shape[-1], r.shape[-1])
    m = m[lo:-1, :v]
    r = r[:m.shape[0], :v]
    lm, lr = F.log_softmax(m, -1), F.log_softmax(r, -1)
    kl = (lr.exp() * (lr - lm)).sum(-1)
    tgt = torch.tensor(s["ids"][lo + 1:], device=dev)
    res["kl"].append(kl.cpu())
    res["top1"].append((lm.argmax(-1) == lr.argmax(-1)).float().cpu())
    res["nll_ref"].append((-lr.gather(1, tgt[:, None])[:, 0]).cpu())
    res["nll_model"].append((-lm.gather(1, tgt[:, None])[:, 0]).cpu())
    res["seq"].append(torch.full((kl.numel(),), b, dtype=torch.int32))
    print(f"{s['category']}/{s['name']}: n {kl.numel()} KL {kl.mean():.5f} top-1 {res['top1'][-1].mean():.4f}", flush=True)


def summary(out):
    cats = {}
    for i, m in enumerate(out["meta"]):
        cats.setdefault(m["category"], []).append(i)
    def line(name, mask):
        kl, t1 = out["kl"][mask], out["top1"][mask]
        nr, nm = out["nll_ref"][mask], out["nll_model"][mask]
        print(f"{name:>14}: n {kl.numel():6d} KL mean {kl.mean():.5f} median {kl.median():.5f} p99 {kl.quantile(0.99):.4f}"
              f" top-1 {t1.mean():.4f} ppl ref {nr.mean().exp():.4f} pack {nm.mean().exp():.4f}", flush=True)
    for c, idx in sorted(cats.items()):
        line(c, torch.isin(out["seq"], torch.tensor(idx, dtype=torch.int32)))
    line("ALL", torch.ones_like(out["kl"], dtype=torch.bool))


if __name__ == "__main__":
    main()
