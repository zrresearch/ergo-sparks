#!/usr/bin/env python3
"""Check the ExLlamaV3 `ergo` architecture against ergo_ref.py, layer by layer.

Loads the model with ExLlamaV3 (source checkpoint, so FP16 weights dequantized from MXFP8, or an EXL3 conversion),
walks its modules in forward order one at a time (like eval/model_diff.py) over the token ids saved in an ergo_ref
output, and compares the residual stream after the embedding and after every decoder block with ergo_ref's.

  --isolated: each block gets ergo_ref's input to that layer instead of the previous block's output, so its error is
              its own (the chained run shows how errors compound)

  PYTHONPATH=<exllamav3 ergo branch> test_exl3_vs_ref.py --model DIR --ref REF.pt [--isolated]
"""
import argparse, math

import torch
import torch.nn.functional as F
from exllamav3 import Config, Model
from exllamav3.modules import TransformerBlock


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    ref = torch.load(a.ref)
    config = Config.from_directory(a.model)
    config.override_dynamic_seq_len(2048)
    model = Model.from_config(config)
    states = [torch.tensor([ids], dtype=torch.long) for ids in ref["ids"]]
    params = [{} for _ in states]
    for b in range(len(states)):
        states[b] = model.prepare_inputs(states[b], params[b])
    layer = -1  # -1: embedding output, compared with ref hidden[0]
    worst = 0.0
    for module, _, _ in model.fwd_modules:
        is_block = isinstance(module, TransformerBlock)
        config.stc.begin_deferred_load()
        module.load(dev)
        config.stc.end_deferred_load()
        for b in range(len(states)):
            if is_block and a.isolated:
                states[b] = ref["hidden"][b][layer + 1][None].to(dev, torch.float).clone()
            states[b] = module.forward(states[b], params[b])
        module.unload()
        torch.cuda.empty_cache()
        name = type(module).__name__
        if name == "Embedding" or is_block:
            layer += 1 if is_block else 0
            idx = layer + 1 if is_block else 0
            for b in range(len(states)):
                o = states[b][0].float()
                r = ref["hidden"][b][idx].to(dev)
                rel = ((o - r).norm() / r.norm()).item()
                cos = F.cosine_similarity(o, r, dim=-1).min().item()
                if is_block:
                    worst = max(worst, rel)
                print(f"{'layer ' + str(layer) if is_block else 'embedding'} prompt {b} T={o.shape[0]}: rel L2 {rel:.2e}, "
                      f"min token cos {cos:.6f}, max abs {(o - r).abs().max().item():.3e}, "
                      f"nonfinite {int((~torch.isfinite(o)).sum())}", flush=True)
            if is_block and layer == ref["layers"] - 1:
                break  # the cut-down reference stops here; skip the final norm/head
    print(f"WORST rel diff {worst:.2e} ({'isolated' if a.isolated else 'chained'})")


if __name__ == "__main__":
    main()
