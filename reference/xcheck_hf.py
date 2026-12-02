#!/usr/bin/env python3
"""Cross-check ergo_ref.py against transformers' own ErgoForCausalLM (@626e62ef, eager attention) on the first N
layers. Weights come from the MXFP8 checkpoint through transformers' "ergo" renaming/transposes (conversion_mapping.py
in this folder) and the same MXFP8 dequant; the forward pass is transformers' code. Prints the per-layer difference of
the hidden states against an ergo_ref.py output file.

Each layer is checked on its own: it gets ergo_ref's input to that layer and its output is compared with ergo_ref's,
so only one layer is resident (a MoE layer is ~34 GB in BF16) and the global NoPE layers (3, 7) are covered too.

  PYTHONPATH=<transformers @626e62ef> xcheck_hf.py --model DIR --ref REF.pt
"""
import argparse, gc, json, re

import torch
from ergo_ref import Ckpt, dequant_mx
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoForCausalLM, ErgoRotaryEmbedding

RENAME = [  # transformers conversion_mapping.py "ergo", in order
    (r"^tok_embeddings\.", "model.embed_tokens."), (r"^norm\.", "model.norm."), (r"^output\.", "lm_head."),
    (r"^layers\.", "model.layers."), (r"\.attention_norm\.", ".input_layernorm."),
    (r"\.post_attention_norm\.", ".post_attention_layernorm."), (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
    (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
    (r"\.post_attention_residual\.scale", ".attention_residual_gate.weight"),
    (r"\.post_ffn_residual\.scale", ".feedforward_residual_gate.weight"),
    (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."), (r"\.attention\.wo\.", ".self_attn.o_proj."),
    (r"\.attention\.q_norm\.", ".self_attn.q_norm."), (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
    (r"\.feed_forward\.up\.", ".mlp.up_proj."), (r"\.feed_forward\.down\.", ".mlp.down_proj."),
    (r"\.feed_forward\.gate_kernel$", ".mlp.gate.linear.weight"),
    (r"\.feed_forward\.router_bias$", ".mlp.gate.e_score_correction_bias"),
    (r"\.feed_forward\.up_proj$", ".mlp.experts.up_proj"), (r"\.feed_forward\.down_proj$", ".mlp.experts.down_proj"),
    (r"\.feed_forward\.expert_output_norm\.scale", ".mlp.experts.post_expert_norm.weight"),
    (r"\.feed_forward\.shared_up_proj$", ".mlp.shared_experts.up_proj.weight"),
    (r"\.feed_forward\.shared_down_proj$", ".mlp.shared_experts.down_proj.weight"),
    (r"\.feed_forward\.shared_expert_output_norm\.scale", ".mlp.shared_experts.norm.weight"),
]
TRANSPOSE = ("gate_kernel", "shared_up_proj", "shared_down_proj")


def hf_name(k):
    for a, b in RENAME:
        k = re.sub(a, b, k)
    return k


def build_layer(ck, base, i):
    """a one-layer ErgoModel holding layer i (its type and weights), on the GPU"""
    cfg = dict(base)
    lt = ErgoConfig(**base).layer_types[i]
    mt = ErgoConfig(**base).mlp_layer_types[i]
    cfg.update(num_hidden_layers=1, layer_types=[lt], mlp_layer_types=[mt])
    config = ErgoConfig(**cfg)
    config._attn_implementation = "eager"
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = ErgoForCausalLM(config)
    torch.set_default_dtype(torch.float32)
    params = {n: p for n, p in list(model.named_parameters()) + list(model.named_buffers()) if n.startswith("model.layers.0.")}
    sd = {}
    for k in ck.map:
        if not k.startswith(f"layers.{i}.") or k.endswith("_scale") and not k.endswith(".scale"):
            continue
        n = hf_name(k).replace(f"model.layers.{i}.", "model.layers.0.")
        if k.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):  # routed experts: dequant, (out,in)->(in,out)
            w = ck.get(k, "cpu")
            s = ck.get(k + "_scale", "cpu")
            t = torch.stack([dequant_mx(w[e].cuda(), s[e].cuda()).T.contiguous() for e in range(w.shape[0])])
            del w, s
        else:
            t = ck.get(k)
            if k.endswith(TRANSPOSE):
                t = t.T.contiguous()
        assert n in params, (k, n)
        assert tuple(params[n].shape) == tuple(t.shape), (k, n, params[n].shape, t.shape)
        sd[n] = t.to(params[n].dtype)
    missing = set(params) - set(sd)
    assert not missing, missing
    model.load_state_dict(sd, strict=False, assign=True)
    model.model.rotary_emb = ErgoRotaryEmbedding(config, device="cuda")
    model.model.norm = torch.nn.Identity()  # the model's final norm is not part of the layer; output is taken by hook
    return model.model.eval(), lt, mt


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    ck = Ckpt(a.model)
    base = {k: v for k, v in ck.cfg.items() if k != "quantization_config"}
    ref = torch.load(a.ref)
    worst = 0.0
    for i in range(a.start, ref["layers"]):
        m, lt, mt = build_layer(ck, base, i)
        out = []
        h = m.layers[0].register_forward_hook(lambda mod, inp, o: out.append(o[0] if isinstance(o, tuple) else o))
        for j in range(len(ref["ids"])):
            out.clear()
            x = ref["hidden"][j][i].cuda()  # FP32 residual stream entering layer i, from ergo_ref
            m(inputs_embeds=x[None])
            o, r = out[0][0].float(), ref["hidden"][j][i + 1].cuda()
            rel = ((o - r).norm() / r.norm()).item()
            cos = torch.nn.functional.cosine_similarity(o, r, dim=-1).min().item()
            worst = max(worst, rel)
            print(f"layer {i} ({lt}, {mt}) prompt {j} T={x.shape[0]}: rel L2 {rel:.2e}, min token cos {cos:.6f}, "
                  f"max abs {(o - r).abs().max().item():.3e}", flush=True)
        h.remove()
        del m, out, o, r, x
        gc.collect()  # the module graph has reference cycles; without this each layer's 34 GB lingers (OOM at layer 5)
        torch.cuda.empty_cache()
    print(f"WORST rel diff {worst:.2e}")


if __name__ == "__main__":
    main()
