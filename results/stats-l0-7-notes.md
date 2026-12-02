# Activation ranges, layers 0-7 (ergo_ref, 4 prompts, BF16 branches)

Max |value| per stage (results/stats-l0-7.json). Routed-expert down output before its per-expert RMSNorm reaches
76,300 (layer 5), over FP16's 65,504; relu2 intermediate 38,100. All else < 3,000 (residual stream max 2,450, FP32).

Consequence: the routed expert down GEMM must not write FP16. Exact fix: the per-expert output RMSNorm is
scale-invariant (eps 1e-12), so the expert's down (or up: relu2 squares it) weights can be divided by a constant
at conversion/load with no change to the layer output. ExLlamaV3 has BlockSparseMLP interm_div; TensorFold needs
FP32 down output or a folded scale.
