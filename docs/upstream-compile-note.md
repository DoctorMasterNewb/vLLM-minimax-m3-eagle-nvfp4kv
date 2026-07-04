# DRAFT upstream note: MiniMax-M3 is torch.compile-able — model-class fixes (review before posting)

*Candidate venue: new vLLM issue or comment on #46253 / a model-class PR. Findings from the 2× DGX
Spark GB10 pair (TP=2+EP=2 cross-node, host-staged NCCL), vLLM 0.23.1rc1.dev537, MiniMax-M3 428B
(quantized) + EAGLE3.*

## Claim
`MiniMaxM3SparseForCausalLM/-ConditionalGeneration` are hardcoded into the
breakable-cudagraph auto-enable list (`config/vllm.py`) as not-compile-traceable. With **two
model-class fixes**, `@support_torch_compile` on `MiniMaxM3Model` traces, AOT-compiles (backbone +
EAGLE3 drafter), and serves **coherently** with the standard VLLM_COMPILE piecewise pipeline —
measured **+6% decode over eager on our rig even without cudagraphs** (16.3 vs 15.3 tok/s code-gen;
launch-overhead-bound platforms should see more).

## Fix 1 — attention block must be an opaque custom op (the correctness bug)
`MiniMaxM3SparseAttention.forward` reads runtime state in Python:
`get_forward_context().slot_mapping[...]` (incl. a memory-profiling early-return branch),
`self.kv_cache` passed as a plain tensor arg, and the indexer/attend path. Under
`TorchCompileWithNoGuardsWrapper`, dynamo bakes the *first traced call's* state into the graph —
the profiling run's early-return/unbound-cache — producing deterministic garbage output with no
error (all backends, CG on or off).

Fix: move everything from the fused qknorm+rope+KV-insert through the sparse attend into one
registered custom op (`direct_register_custom_op`, `mutates_args=["qkv", "attn_out"]`, no-op fake)
that looks the layer up via `forward_context.no_compile_layers[layer_name]` **at call time** —
exactly the `unified_attention` pattern. ~60 lines, no kernel changes.

## Fix 2 — `fused_allreduce_gemma_rms_norm` probe is dynamo-fatal
`_can_use_flashinfer` → `PassConfig.default_fi_allreduce_fusion_max_size_mb` is
`functools.lru_cache`-wrapped → hard dynamo error
(`Unsupported: can't handle functions not implemented in python`) the moment the fused-AR path is
traced. Options: mark the probe `@torch._dynamo.disable`, hoist it to init-time, or fall through to
the plain `tensor_model_parallel_all_reduce` + norm path inside compiled regions (numerically
identical where the flashinfer workspace is unavailable anyway).

## Result matrix (our pair; quantized M3 + EAGLE3, fp8 KV)
| config | code-gen tok/s | output |
|---|---|---|
| eager (breakable list default) | 15.3 | ✔ |
| dynamo trace only (backend=eager) | 15.1 | ✔ |
| + inductor | **16.3** | ✔ |
| + piecewise CG (sizes [1]) | 15.8 | ✔ |
| + piecewise CG (sizes [1,2,4,8]) | — | capture OK, **replay garbage** (see caveat) |

Caveat: our checkpoint uses out-of-tree quant kernels (AutoRound-mixed community quant); the bs>1
CG replay corruption is likely those kernels' non-static internal buffers, not core vLLM — needs a
test on an official checkpoint (MXFP8) where kernels are all in-tree.

## Suggested upstream actions
1. Add the attention-block custom op to the M3 model classes (fix 1).
2. Make the fused-AR probe compile-safe (fix 2).
3. Then drop the M3 entries from the breakable auto-enable hardcode — piecewise is strictly better
   (proper `splitting_ops` keeps host-staged collectives out of graphs; no #46253-class capture
   crashes by construction).

Happy to share the exact patch / test on the pair.
