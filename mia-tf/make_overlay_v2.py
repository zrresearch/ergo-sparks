# Build the miav2 q/k/v overlay ahead of the gate (CPU only): same code path as gate_packs.py --layout miav2.
import json, os, re, sys, types
sys.modules.setdefault("exllamav3", types.ModuleType("exllamav3"))
m = types.ModuleType("exllamav3.modules"); m.TransformerBlock = m.BlockSparseMLP = object; sys.modules["exllamav3.modules"] = m
sys.modules["exllamav3"].Config = sys.modules["exllamav3"].Model = object
sys.path.insert(0, "/ergo/src")
import gate_packs
idx = json.load(open("/model/model.safetensors.index.json"))["weight_map"]
file_of = {}
for k, f in idx.items():
    mm = re.match(r"^layers\.(\d+)\.attention\.wqkv\.(trellis|suh|svh|mul1)$", k)
    if mm:
        file_of.setdefault(int(mm.group(1)), {})[mm.group(2)] = f
print(len(file_of), "layers")
gate_packs.make_overlay("/model", "/ergo/overlay-ergo-11t-exl3-25bpw-mul1", 64 * 128, 8 * 128, file_of)
