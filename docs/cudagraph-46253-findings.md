# DRAFT upstream comment for vllm#46253 / PR #46372 — review before posting (as DoctorMasterNewb)

Follow-up from the 2× DGX Spark (GB10) pair — we root-caused the capture crash and the capture
deadlock, and have breakable cudagraphs **capturing AND replaying coherently cross-node without
`CUDA_LAUNCH_BLOCKING`** on the exact model from this issue (MiniMax-M3-class, TP=2 + EP=2,
host-staged NCCL, no GPUDirect). Two independent bugs stack:

**1. The `capture_end()` illegal access = wrong `capture_error_mode`.**
`BreakableCUDAGraphCapture._begin_segment` calls raw `torch.cuda.CUDAGraph.capture_begin()` with
torch's default `capture_error_mode="global"`. When collectives are captured (which is breakable
mode's whole point — `splitting_ops` doesn't apply), NCCL's proxy/progress threads make CUDA calls
during capture; on a host-staged transport those threads are constantly active, and global-mode
capture is invalidated by any other thread's CUDA activity → `cudaErrorIllegalAddress` at
`capture_end()`. NCCL's own docs require thread-local capture mode for captured collectives.
Patching `_begin_segment` to `capture_begin(capture_error_mode="thread_local")` eliminates the
crash deterministically on our pair. This also explains why the standard piecewise path never
reproduces it (collectives excluded from its graphs) and why `CUDA_LAUNCH_BLOCKING=1` "fixes" it
(timing masks the cross-thread invalidation).

**2. The capture deadlock (no-CLB) = rank phase desync.**
With fix 1 alone, capture deadlocks. py-spy on the hung pair: rank 1 had *finished* its capture and
was back in `worker_busy_loop` polling for the next RPC, while rank 0 was wedged inside `_capture`
at `torch.cuda.empty_cache()`, waiting on GPU work that needs a peer collective rank 1 will never
execute. The ranks drift across the warmup/capture phases of `_warmup_and_capture`. A CPU-group
barrier at capture entry + at each eager break (capture-time only; replay untouched) fixes it.

**3. Replay correctness: current main is fine.** With fixes 1+2, replay output is coherent
(temp-0 verified) — the weak-ref static-buffer machinery in `add_eager` does its job. Our June
report of garbage replay was against an older build + our own eager-break monkeypatch; not
reproducible on current main once capture succeeds.

Caveats we still see:
- Works with `cudagraph_capture_sizes=[1]`; adding [2,4,8] crashes again at the first larger-batch
  capture — some batch>1 kernel path in this model is still capture-unsafe (untriaged; may be
  model-specific quant/MoE kernels).
- Honest perf note: on our pair the successful graphs are net-neutral (14.6 tok/s either way) —
  breakable mode disables the compile pipeline and the captured segments between per-layer eager
  attention breaks are small, so launch overhead survives. The real decode win for these
  architectures likely needs `@support_torch_compile` on the model class rather than breakable
  graphs.

Suggested upstream changes:
1. `_begin_segment`: pass `capture_error_mode="thread_local"` (or expose it, defaulting to
   thread-local when the TP group spans hosts / custom all-reduce is disabled).
2. Synchronize ranks entering breakable capture (CPU-group barrier at capture start and eager
   breaks) — cheap, capture-time only.
Happy to test a revision on the pair; the reproducer setup is unchanged from the issue.
