#!/usr/bin/env python3
"""Standalone, layer-streaming PyTorch reference for Amazon Ergo, read straight from the MXFP8 checkpoint.

Follows transformers' modeling_ergo.py @626e62ef (in this folder) operation by operation, including its dtypes:
FP32 residual stream, BF16 branches, FP32 norms and residual gates, router and LM head as BF16 x BF16 -> FP32.
Only one decoder layer is resident at a time and routed experts are dequantized one by one as tokens hit them, so it
runs any prefix of the 64 layers on one GB10 (the 8-layer cut-down is shards 1-9).

  ergo_ref.py --model DIR --layers 8 --prompts prompts.json --out OUT.pt

prompts.json is a list of strings (encoded with the checkpoint's tokenizer.json, BOS prepended) or of token-id lists.
OUT.pt holds the token ids, the hidden state after the embedding and after every layer (FP32, [n_layers+1, T, H] per
prompt), the router's top-k ids per MoE layer, and the logits of the last position of the final norm + LM head
applied to the last layer run (for a cut-down model these only serve as a comparison point).
"""
import argparse, gc, json, math, os, resource, time

import torch
import torch.nn.functional as F
from safetensors import safe_open


STATS = None  # name -> max |value| seen, when --stats is given (FP16 headroom for the ExLlamaV3 port)


def st(name, t):
    if STATS is not None and t.numel():
        STATS[name] = max(STATS.get(name, 0.0), t.detach().abs().max().float().item())
    return t


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        self.files = {}

    def f(self, name):
        fn = self.map[name]
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(self.d, fn), framework="pt", device="cpu")
        return self.files[fn]

    def get(self, name, dev="cuda"):
        return self.f(name).get_tensor(name).to(dev)

    def close_layer(self, i):
        """drop the open handles of files that hold only layer-i tensors (one layer per shard in Ergo's checkpoints)"""
        fns = {fn for k, fn in self.map.items() if k.startswith(f"layers.{i}.")}
        for fn in fns:
            if all(k.startswith(f"layers.{i}.") for k, f in self.map.items() if f == fn):
                self.files.pop(fn, None)

    def has(self, name):
        return name in self.map

    def expert(self, prefix, e, dev="cuda"):
        """(up [I, H], down [H, I]) of routed expert e, dequantized from MXFP8 (E4M3 values, E8M0 scale per 32 along
        the input dim) to BF16."""
        out = []
        for p in ("up_proj", "down_proj"):
            w = self.f(f"{prefix}.{p}").get_slice(f"{prefix}.{p}")[e].to(dev)
            s = self.f(f"{prefix}.{p}_scale").get_slice(f"{prefix}.{p}_scale")[e].to(dev)
            out.append(dequant_mx(w, s))
        return out


def dequant_mx(w, s, block=32):
    n, k = w.shape
    scale = torch.exp2(s.float() - 127.0)  # E8M0
    return (w.float().view(n, k // block, block) * scale.unsqueeze(-1)).view(n, k).to(torch.bfloat16)


def rms(x, w, eps):
    return F.rms_norm(x.float(), w.shape, w.float(), eps)


def mm32(x, w):
    """x [T, K] bf16 @ w[N, K].T with FP32 output, as ErgoLinearWithFP32Output does on CUDA"""
    return torch.mm(x.to(torch.bfloat16), w.to(torch.bfloat16).T, out_dtype=torch.float32)


def relu2(x):
    return torch.square(F.relu(x))


def rope(x, cos, sin):
    # interleaved pairs (x[0::2], x[1::2]), as modeling_ergo.rotate_half; computed in FP32, rounded back
    dt = x.dtype
    x = x.float()
    x1, x2 = x[..., ::2], x[..., 1::2]
    rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return (x * cos + rot * sin).to(dt)


def attention(ck, L, h, cfg, pos, sliding):
    """h [T, H] bf16 (after input norm) -> [T, H] bf16"""
    T = h.shape[0]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["hidden_size"] // cfg["num_attention_heads"]
    eps = cfg["rms_norm_eps"]
    qkv = st(f"{L}.attn.qkv", F.linear(h, ck.get(f"{L}.attention.wqkv.weight"))).view(T, nh + 2 * nkv, hd)
    q, k, v = qkv.split((nh, nkv, nkv), dim=1)
    q = rms(q, ck.get(f"{L}.attention.q_norm.weight"), eps).to(h.dtype)
    k = rms(k, ck.get(f"{L}.attention.k_norm.weight"), eps).to(h.dtype)
    if sliding:  # RoPE on sliding layers only; global layers are NoPE
        inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float) / hd))
        fr = pos[:, None].double() * inv.to(pos.device, torch.double)
        emb = torch.repeat_interleave(fr, 2, dim=-1)
        cos, sin = emb.cos().to(h.dtype)[:, None, :], emb.sin().to(h.dtype)[:, None, :]
        q, k = rope(q, cos.float(), sin.float()), rope(k, cos.float(), sin.float())
    if cfg.get("global_attention_scale") is not None and not sliding:
        s = torch.tensor(cfg["global_attention_scale"] ** 0.5).to(h.dtype)
        q, k = q * s, k * s
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))  # [heads, T, hd]
    rep = nh // nkv
    k = k.repeat_interleave(rep, dim=0)
    v = v.repeat_interleave(rep, dim=0)
    i = torch.arange(T, device=h.device)
    allowed = i[None, :] <= i[:, None]
    if sliding:
        allowed &= (i[:, None] - i[None, :]) < cfg.get("local_attention_window", 512)
    mask = torch.zeros(T, T, device=h.device, dtype=h.dtype).masked_fill(~allowed, float("-inf"))
    a = torch.matmul(q, k.transpose(1, 2)) * (hd ** -0.5) + mask
    a = torch.softmax(a, dim=-1, dtype=torch.float32).to(h.dtype)
    o = torch.matmul(a, v).transpose(0, 1).reshape(T, nh * hd)
    return st(f"{L}.attn.out", F.linear(o, ck.get(f"{L}.attention.wo.weight")))


def moe(ck, L, h, cfg, rec):
    """h [T, H] bf16 -> [T, H] bf16"""
    eps = cfg["rms_norm_eps"]
    P = f"{L}.feed_forward"
    logits = mm32(h, ck.get(f"{P}.gate_kernel").T.contiguous().float())
    scores = logits.sigmoid()
    idx = (scores + ck.get(f"{P}.router_bias").float()).topk(cfg["num_experts_per_tok"], sorted=False).indices
    wts = scores.gather(1, idx)
    wts = (wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg["moe_routed_scaling_factor"]).to(h.dtype).float()
    rec.append(idx.sort(-1).values.cpu())
    norm_w = ck.get(f"{P}.expert_output_norm.scale").float()
    T, K = idx.shape
    per = torch.zeros(T, K, h.shape[1], device=h.device, dtype=h.dtype)
    for e in idx.unique().tolist():
        up, down = ck.expert(P, e)
        m = idx == e
        tok = m.any(-1).nonzero().squeeze(-1)
        u = st(f"{L}.exp.up", F.linear(h[tok], up))
        y = st(f"{L}.exp.down", F.linear(st(f"{L}.exp.relu2", relu2(u)), down))  # [n, H] bf16
        y = (F.rms_norm(y.float(), (y.shape[-1],), eps=eps) * norm_w[e]).to(h.dtype)
        slot = m[tok].float().argmax(-1)
        per[tok, slot] = y
    routed = st(f"{L}.moe.routed", (per * wts.unsqueeze(-1)).sum(1).to(h.dtype))
    su = ck.get(f"{P}.shared_up_proj").T  # stored (in, out)
    sd = ck.get(f"{P}.shared_down_proj").T
    sh = st(f"{L}.shared.down", F.linear(st(f"{L}.shared.relu2", relu2(st(f"{L}.shared.up", F.linear(h, su)))), sd))
    sh = rms(sh, ck.get(f"{P}.shared_expert_output_norm.scale"), eps).to(h.dtype)
    return routed + sh


def dense(ck, L, h):
    u = st(f"{L}.dense.up", F.linear(h, ck.get(f"{L}.feed_forward.up.weight")))
    return st(f"{L}.dense.down", F.linear(st(f"{L}.dense.relu2", relu2(u)), ck.get(f"{L}.feed_forward.down.weight")))


def gate(x, resid, w):
    w = w.float()
    b = w.sigmoid()
    return b * x + torch.sqrt(1.0 + b) * torch.exp(-0.5 * F.softplus(w)) * resid


def layer(ck, i, x, cfg, pos, rec):
    L = f"layers.{i}"
    eps = cfg["rms_norm_eps"]
    sliding = (i + 1) % cfg.get("global_attention_every_n_layers", 4) != 0
    h = rms(x, ck.get(f"{L}.attention_norm.weight"), eps).to(torch.bfloat16)
    h = attention(ck, L, h, cfg, pos, sliding)
    h = rms(h, ck.get(f"{L}.post_attention_norm.weight"), eps)
    x = gate(h, x, ck.get(f"{L}.post_attention_residual.scale"))
    h = rms(x, ck.get(f"{L}.ffn_norm.weight"), eps).to(torch.bfloat16)
    h = dense(ck, L, h) if ck.has(f"{L}.feed_forward.up.weight") else moe(ck, L, h, cfg, rec)
    h = rms(h, ck.get(f"{L}.post_ffn_norm.weight"), eps)
    return st(f"{L}.resid", gate(h, x, ck.get(f"{L}.post_ffn_residual.scale")))


def layer_batch(ck, i, xs, cfg, rec):
    """layer() for several sequences at once: attention per sequence, the feed-forward half (token-wise) on all
    tokens together, so each routed expert is dequantized once per layer instead of once per sequence"""
    L = f"layers.{i}"
    eps = cfg["rms_norm_eps"]
    sliding = (i + 1) % cfg.get("global_attention_every_n_layers", 4) != 0
    mid = []
    for x in xs:
        pos = torch.arange(x.shape[0], device="cuda")
        h = rms(x, ck.get(f"{L}.attention_norm.weight"), eps).to(torch.bfloat16)
        h = attention(ck, L, h, cfg, pos, sliding)
        h = rms(h, ck.get(f"{L}.post_attention_norm.weight"), eps)
        mid.append(gate(h, x, ck.get(f"{L}.post_attention_residual.scale")))
    x = torch.cat(mid)
    h = rms(x, ck.get(f"{L}.ffn_norm.weight"), eps).to(torch.bfloat16)
    h = dense(ck, L, h) if ck.has(f"{L}.feed_forward.up.weight") else moe(ck, L, h, cfg, rec)
    h = rms(h, ck.get(f"{L}.post_ffn_norm.weight"), eps)
    out = gate(h, x, ck.get(f"{L}.post_ffn_residual.scale"))
    return list(out.split([m.shape[0] for m in mid]))


def encode(model, prompts):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    bos = json.load(open(os.path.join(model, "config.json")))["bos_token_id"]
    out = []
    for p in prompts:
        ids = p if isinstance(p, list) else tok.encode(p, add_special_tokens=False).ids
        out.append(ids if ids and ids[0] == bos else [bos] + ids)
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", help="write max |activation| per layer and stage to this JSON")
    ap.add_argument("--all-logits", action="store_true", help="also save FP32 logits at every position (full model: the KL gate)")
    ap.add_argument("--no-hidden", action="store_true", help="do not keep the per-layer hidden states (long texts: logits only)")
    ap.add_argument("--batch-ffn", action="store_true", help="run the feed-forward half on all sequences' tokens at once "
                    "(many sequences: each expert dequantized once per layer; per-token math unchanged, GEMM shapes differ)")
    a = ap.parse_args()
    global STATS
    if a.stats:
        STATS = {}
    ck = Ckpt(a.model)
    cfg = ck.cfg
    prompts = json.load(open(a.prompts))
    # entries: a string, a list of token ids, or {"ids": [...], "name", "category", "score_from"} (kept as "meta")
    meta = [{k: p[k] for k in ("name", "category", "score_from")} if isinstance(p, dict) else None for p in prompts]
    seqs = encode(a.model, [p["ids"] if isinstance(p, dict) else p for p in prompts])
    emb = ck.get("tok_embeddings.weight", "cpu")
    xs = [emb[torch.tensor(s)].float().cuda() for s in seqs]
    del emb
    hidden = [[x.cpu()] for x in xs]
    routes = [[] for _ in seqs]
    for i in range(a.layers):
        t = time.time()
        if a.batch_ffn:
            xs = layer_batch(ck, i, xs, cfg, [])
        for j, x in enumerate(xs):
            if not a.batch_ffn:
                pos = torch.arange(x.shape[0], device="cuda")
                xs[j] = layer(ck, i, x, cfg, pos, routes[j])
            if not a.no_hidden:
                hidden[j].append(xs[j].cpu())
        ck.close_layer(i)
        gc.collect()
        alloc, resv = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
        torch.cuda.empty_cache()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"layer {i}: {time.time() - t:.1f}s  |x| {[round(x.norm().item() / math.sqrt(x.numel()), 4) for x in xs]}  "
              f"cuda alloc {alloc:.1f} GiB, reserved {resv:.1f} GiB, peak rss {rss:.1f} GiB", flush=True)
    nw = ck.get("norm.weight")
    head = ck.get("output.weight")
    last = [mm32(rms(x[-1:], nw, cfg["rms_norm_eps"]), head).cpu() for x in xs]
    out = {"ids": seqs, "routes": routes, "last_logits": last,
           "layers": a.layers, "model": os.path.abspath(a.model)}
    if not a.no_hidden:
        out["hidden"] = [torch.stack(h) for h in hidden]
    if any(meta):
        out["meta"] = meta
    if a.all_logits:
        # with meta score_from: only the positions that predict scored tokens (from score_from - 1) are kept
        lf = [max((m or {}).get("score_from", 0) - 1, 0) for m in meta]
        out["logits"] = [mm32(rms(x[f:], nw, cfg["rms_norm_eps"]), head).cpu() for x, f in zip(xs, lf)]
        out["logits_from"] = lf
    torch.save(out, a.out)
    print(f"saved {a.out}")
    if a.stats:
        json.dump(STATS, open(a.stats, "w"), indent=1)
        print(f"stats {a.stats}")


if __name__ == "__main__":
    main()
