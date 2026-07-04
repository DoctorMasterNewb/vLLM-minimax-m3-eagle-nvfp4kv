# MiniMax-M3 on 2× DGX Spark: EAGLE3 + nvfp4 KV (262k ctx) + torch.compile

Serving **MiniMax-M3 (428B MoE + vision)** on **2× NVIDIA DGX Spark (GB10, sm_121)** at
**12.6 tok/s prose / 15.5 code (peaks ~19–20), 262,144-token context (359k-token KV pool)**, with
working vision, OpenAI tool-calling, and a clean `reasoning` field — up from ~5 tok/s / 40k ctx bare.

This repo is the full mod stack + recipes so others can reproduce, test, and improve it.

| Stage | Prose tg128 | Code-gen | Max ctx |
|---|---|---|---|
| bare eager (June baseline) | ~5 | — | 40k |
| + EAGLE3 spec decode | 13.7 | 15.1 | 40k |
| + fp8 KV | 13.3 | 15.3 | 102k |
| + torch.compile (inductor) | ~13 | **16.3** | 102k |
| **+ nvfp4 KV (production)** | 12.6 | 15.5 | **262k** |

Benchmarks: `llama-benchy` pp2048/tg128 depth 0 ×3 runs, single-stream, temp-0-verified coherent.

## The three unlocks

1. **EAGLE3 speculative decoding** (`Inferact/MiniMax-M3-EAGLE3`, 1-layer draft). Cross-node decode
   on Spark is latency-bound on ~120 host-staged NCCL all-reduces/token (no GPUDirect); spec decode
   amortizes each expensive verify pass across ~2.4–3.2 accepted tokens. `num_speculative_tokens=3`
   is the measured optimum (5 + draft_tp=1 is WORSE: prose accepts ~0 at positions 4–5).
2. **nvfp4 4-bit KV cache** — port of
   [tonyd2wild's phase-2 inline-dequant mod](https://github.com/tonyd2wild/MiniMax-M3-AWQ-1M-NVFP4-KV-4x-DGX-Spark)
   (3-way-merged onto vLLM dev537): 90→52 KB/token, pool 359k tokens on 2 nodes at **-5% decode**
   (we're comm-bound; the inline dequant hides). 180k-token needle recall verified.
3. **torch.compile piecewise** — M3 is hardcoded as non-compileable upstream; it isn't. Two fixes
   (see `docs/upstream-compile-note.md`): (a) the attention block reads forward-context state in
   Python at trace time → wrap qknorm+KV-insert+indexer+attend in ONE opaque custom op with runtime
   lookups (`m3_sparse_attn_block` in `mod/model.py`); (b) the fused-allreduce flashinfer probe is
   `lru_cache`-wrapped (dynamo-fatal) → compile-safe fallback (shim `M3_COMPILE_SAFE_AR=1`).

Plus serving-layer fixes: pure-python **tool parser** (`minimax_m3_xml`) for M3's XML `<invoke>`
format (the built-in needs a missing Rust ext on aarch64; `minimax_m2` returns empty args) and a
**reasoning parser** (`m3_mmthink`) that cleanly splits `<mm:think>` into the `reasoning` field
(the built-in leaks the tags AND costs ~30% throughput). Both in `parsers/`, loaded on every rank
by the shim.

## Layout

```
mod/            patched vLLM files (nvfp4-KV port + compile fixes) + Dockerfile overlay
shim/           vllm.general_plugins entry-point shim (quant registration, env-gated patches,
                all-ranks parser loading) — install with `pip install --no-deps -e shim/`
parsers/        tool + reasoning parser plugin (one file, both parsers)
recipes/        sparkrun YAMLs: production (262k nvfp4+compile), fp8-102k compile, fp8-102k eager
m3-config-surgery.py   idempotent config.json fixes for the AutoRound checkpoint (run per node)
docs/           upstream notes: compile-ability findings, cudagraph #46253 root causes
```

## Reproduce (2× GB10, direct-cabled RoCE)

Prereqs: vLLM nightly **0.23.1rc1.dev537**-era image (needs `SupportsEagle3` on the M3 classes and
the nvfp4 KV core plumbing), [sparkrun](https://github.com/eugr/sparkrun) or equivalent multi-node
launcher, model `aquaman164/MiniMax-M3-AutoRound-3.2bit-longctx` (188 GB) +
`Inferact/MiniMax-M3-EAGLE3` in the HF cache on both nodes.

```bash
# 1. per node: fix the checkpoint config (quant_method rename + text_config force-attrs)
python3 m3-config-surgery.py

# 2. build the overlay image (COPY-only, no vLLM rebuild) — both nodes
cd mod && docker build -t <your-vllm-image>:m3-nvfp4kv-compile .

# 3. stage shim + parsers where the recipes mount them (see recipes/*.yaml pre_exec)
#    ~/.cache/huggingface/m3port/{shim,OneCompression}, parsers file alongside

# 4. launch
sparkrun run recipes/production-262k-compiled.yaml --hosts <head>,<worker> --no-follow
```

Key serve flags (full command in the recipes): `--quantization autoround_mixed`,
`--kv-cache-dtype nvfp4`, `--speculative-config '{"method":"eagle3",...,"num_speculative_tokens":3}'`,
`--block-size 128 --attention-backend TRITON_ATTN` (mandatory for MSA), util **0.89**,
`--limit-mm-per-prompt '{"image":4,"video":0}'` (video profiling at long ctx eats ~6 GiB),
`--compilation-config '{"cudagraph_mode":"NONE","mode":3}'`, tool/reasoning parser flags.

## Known limits / open items (help welcome)

- **Piecewise cudagraph replay**: capture works (sizes [1] replays coherently; net-neutral perf),
  but sizes >1 capture-then-garbage — suspected non-static internal buffers in the out-of-tree
  AutoRound/OneComp Triton MoE kernels. Fixing this is the next real decode win.
- **Breakable-cudagraph root causes** (vLLM #46253): `capture_error_mode="global"` is invalidated by
  NCCL proxy threads on host-staged transport (fix: thread_local) + rank phase-desync (fix: capture
  barrier). Both posted upstream; shim has env-gated patches (`M3_CG_THREADLOCAL_CAPTURE`,
  `M3_CG_CAPTURE_BARRIER`) for testing.
- PP=2: draft lacks `SupportsPP`, and vLLM splits stages by layer count — byte-uneven for mixed-bit
  quants (our stage-1 hit ~119 GiB → unified-mem OOM). Use `VLLM_PP_LAYER_PARTITION` if you try.
- The upstream-able model-class fixes are summarized in `docs/upstream-compile-note.md`.

## Credits

- nvfp4-KV mod: **tonyd2wild / Topia Labs** (phase-2 inline dequant; MiMo nvfp4-KV lineage),
  on **CosmicRaisins'** M3-AWQ base recipe.
- EAGLE3 draft: **Inferact** (TorchSpec-trained).
- AutoRound-mixed quant: **aquaman164**; OneCompression kernels: Fujitsu OneComp.
- Assembled, ported to dev537, compile fixes, parsers, benchmarks: DoctorMasterNewb + Claude.

Licenses of upstream components apply to their respective files (vLLM: Apache-2.0).
