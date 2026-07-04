"""vLLM general-plugin shim: register the AutoRound-mixed quant + the M3
key-translating loader inside every `vllm serve` worker (head + cross-node).

vLLM calls this via the `vllm.general_plugins` entry point at engine startup,
which is the correct moment (vLLM is importable, before model/quant resolution).
Importing the two modules runs their @register_quantization_config /
ModelRegistry.register_model side-effects (same effect as the author's
serve_m3_official.py doing `import m3_quant; import m3_official_loader`).
"""
import os
import sys


class _NoOpLock:
    """Picklable, uncontended replacement for a spawn-context Lock.

    Survives spawn pickling with no named POSIX semaphore, so the spawned child
    never calls SemLock._rebuild (which races to FileNotFoundError on this GB10
    cluster). Functionally correct here because local_world_size==1 -> the
    executor's shared_worker_lock is never actually contended."""

    def acquire(self, *a, **k):
        return True

    def release(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        pass


def _patch_spawn_semrace():
    """GB10 cross-node spawn SemLock race fix.

    vLLM forces `spawn` for workers (CUDA is initialized in the parent before
    the executor spawns -> fork is unsafe: 'CUDA driver initialization failed').
    But spawn dies during worker creation here: the executor pickles
    `context.Lock()` (a named POSIX semaphore) to the spawned child, whose
    `SemLock._rebuild` raises FileNotFoundError because the semaphore is unlinked
    before the child attaches -> head hangs at NCCL rendezvous 601s ->
    DistStoreError. Tried suppressing resource_tracker unlink: insufficient
    (the tracker process itself unlinks).

    Real fix: override the worker mp-context's `.Lock()` to a picklable no-op
    lock so no named semaphore is created/pickled. Spawn still used for workers
    (CUDA-safe); only the uncontended shared_worker_lock changes. Patches the
    module-level `get_mp_context` used by MultiprocExecutor; runs in the parent
    (head EngineCore + worker run_headless main) before the executor is built."""
    try:
        import multiprocessing as _mp
        import vllm.v1.executor.multiproc_executor as _mpe

        class _CtxWrap:
            """Delegates everything to the real spawn context except Lock()."""

            def __init__(self, base):
                self._base = base

            def Lock(self, *a, **k):
                return _NoOpLock()

            def __getattr__(self, name):
                return getattr(self._base, name)

        def _ctx_with_noop_lock():
            return _CtxWrap(_mp.get_context("spawn"))

        _mpe.get_mp_context = _ctx_with_noop_lock
        print("[m3_port_plugin] patched get_mp_context -> spawn + NoOpLock "
              "(GB10 spawn SemLock-race fix)", flush=True)
    except Exception as e:
        print(f"[m3_port_plugin] spawn-semrace patch FAILED: {e}", flush=True)


def _patch_flashinfer_norm():
    """dev197/cu130 flashinfer CUTLASS-DSL kernels ICE at compile time
    ('llvm.mlir.global_dtors op requires attribute data' MLIR verification bug).
    M3 sets use_gemma_norm=true, so vllm's native minimax_m3 model calls
    flashinfer.norm.gemma_rmsnorm / gemma_fused_add_rmsnorm (lazy import inside
    the norm forward) -> ICE during the post-load profile run -> engine dies.
    Replace flashinfer.norm.* with pure-torch equivalents (fp32 normalization
    stats; gemma uses 1+weight) — numerically equivalent. The model's call-time
    `from flashinfer.norm import ...` then resolves to these."""
    try:
        import torch
        import flashinfer.norm as fn

        def _rms(x, w, eps, gemma):
            dt = x.dtype
            xf = x.float()
            xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            wf = w.float()
            out = xn * (1.0 + wf) if gemma else xn * wf
            return out.to(dt)

        def rmsnorm(input, weight, eps=1e-6, out=None, enable_pdl=None):
            r = _rms(input, weight, eps, False)
            if out is not None:
                out.copy_(r)
                return out
            return r

        def gemma_rmsnorm(input, weight, eps=1e-6, out=None, enable_pdl=None):
            r = _rms(input, weight, eps, True)
            if out is not None:
                out.copy_(r)
                return out
            return r

        def fused_add_rmsnorm(input, residual, weight, eps=1e-6, enable_pdl=None):
            nr = input + residual
            nm = _rms(nr, weight, eps, False)
            residual.copy_(nr)
            input.copy_(nm)

        def gemma_fused_add_rmsnorm(input, residual, weight, eps=1e-6, enable_pdl=None):
            nr = input + residual
            nm = _rms(nr, weight, eps, True)
            residual.copy_(nr)
            input.copy_(nm)

        fn.rmsnorm = rmsnorm
        fn.gemma_rmsnorm = gemma_rmsnorm
        fn.fused_add_rmsnorm = fused_add_rmsnorm
        fn.gemma_fused_add_rmsnorm = gemma_fused_add_rmsnorm
        print("[m3_port_plugin] patched flashinfer.norm -> torch "
              "(dev197 CUTLASS-DSL ICE workaround)", flush=True)
    except Exception as e:
        print(f"[m3_port_plugin] flashinfer-norm patch FAILED: {e}", flush=True)


def _patch_breakable_allreduce():
    """Make the cross-node all-reduce an EAGER BREAK POINT during breakable-
    cudagraph capture (GB10 cross-node cudagraph fix).

    On GB10 (no GPUDirect) NCCL is host-staged and a cross-node all-reduce is
    NOT CUDA-graph-capturable → PIECEWISE/breakable capture faults with illegal
    memory access at capture_end(). vLLM already excludes attention from capture
    via `eager_break_during_capture` (runs it eagerly between captured compute
    segments); M3's all-reduce is fused into `fused_allreduce_gemma_rms_norm`
    and was never decorated, so it gets captured.

    Fix: replace `fused_allreduce_gemma_rms_norm` with an IN-PLACE fallback
    (eager-break outputs MUST be stable buffers — a fresh tensor changes address
    each replay and corrupts downstream segments) and decorate it so the NCCL
    all-reduce runs eagerly. Reuses the in-place gemma norm from
    _patch_flashinfer_norm (must run first). No vLLM rebuild needed."""
    import os
    import sys
    os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    try:
        import torch
        import torch.distributed as _dist
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.distributed.parallel_state import get_tp_group
        import vllm.distributed.communication_op as _comm

        _orig_ar = _comm.tensor_model_parallel_all_reduce

        @eager_break_during_capture
        def _tp_ar_inplace(input_):
            # TRUE in-place NCCL all-reduce on the caller's (static, weak-ref'd)
            # buffer: torch.distributed.all_reduce reduces in place (sendbuff ==
            # recvbuff), so there is NO temp tensor and NO copy. The host-staged
            # collective runs eagerly in the break; the result lands at a STABLE
            # address that the downstream captured segment reads (a fresh tensor
            # would change address each replay and corrupt the graph).
            grp = get_tp_group()
            if getattr(grp, "world_size", 1) > 1:
                _dist.all_reduce(input_, group=grp.device_group)
            return input_

        # Patch the source + rebind every module that imported it by name
        # (moe_runner, vllm.distributed re-export, embedding, etc.).
        _comm.tensor_model_parallel_all_reduce = _tp_ar_inplace
        _n = 0
        for _mod in list(sys.modules.values()):
            if _mod is not None and getattr(_mod, "tensor_model_parallel_all_reduce", None) is _orig_ar:
                _mod.tensor_model_parallel_all_reduce = _tp_ar_inplace
                _n += 1

        # Route the fused all-reduce+norm through the (now eager-break) all-reduce
        # instead of the uncapturable flashinfer fused-AR fast path.
        import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as far

        def _fused_fallback(hidden_states, residual, norm):
            if get_tensor_model_parallel_world_size() == 1:
                return norm(hidden_states, residual)
            reduced = _tp_ar_inplace(hidden_states)   # eager-break, in-place
            return norm(reduced, residual)            # captured gemma add+norm
        far.fused_allreduce_gemma_rms_norm = _fused_fallback
        try:
            import vllm.models.minimax_m3.nvidia.model as _m
            _m.fused_allreduce_gemma_rms_norm = _fused_fallback
        except Exception:
            pass
        print(f"[m3_port_plugin] patched tensor_model_parallel_all_reduce -> "
              f"eager-break in-place across {_n} modules + fused-AR fallback "
              f"(GB10 cross-node cudagraph fix)", flush=True)
    except Exception as e:
        print(f"[m3_port_plugin] breakable-allreduce patch FAILED: {e}", flush=True)




def _patch_capture_barrier():
    """M3_CG_CAPTURE_BARRIER=1: CPU-group barrier at every eager-break during
    breakable-cudagraph CAPTURE. On host-staged NCCL (GB10, no GPUDirect) the
    two ranks drift while recording; a captured collective's CPU proxy then
    desyncs -> illegal access at capture_end (the June/#46253 race). CLB=1
    fixes it by serializing everything but cripples runtime. Instead: re-sync
    ranks at each eager break (attention = every layer), capture-time only —
    replay is untouched.
    """
    try:
        from vllm.compilation import breakable_cudagraph as bc
    except ImportError:
        return
    orig_add_eager = bc.BreakableCUDAGraphCapture.add_eager
    orig_enter = bc.BreakableCUDAGraphCapture.__enter__

    def _barrier():
        try:
            from vllm.distributed.parallel_state import get_world_group
            g = get_world_group()
            if g.world_size > 1:
                import torch.distributed as dist
                dist.barrier(group=g.cpu_group)
        except Exception:
            pass

    def add_eager(self, fn):
        _barrier()
        return orig_add_eager(self, fn)

    def __enter__(self):
        _barrier()
        return orig_enter(self)

    bc.BreakableCUDAGraphCapture.add_eager = add_eager
    bc.BreakableCUDAGraphCapture.__enter__ = __enter__
    print("[m3_port_plugin] capture-barrier armed: CPU barrier at capture entry + every eager break", flush=True)



def _patch_threadlocal_capture():
    """M3_CG_THREADLOCAL_CAPTURE=1: breakable capture with
    capture_error_mode="thread_local" instead of torch's default "global".
    NCCL requires thread-local capture mode when collectives are captured —
    its proxy/progress threads make CUDA calls that INVALIDATE a global-mode
    capture (host-staged transport on GB10 = constant proxy activity).
    vLLM's piecewise path never captures collectives so it never sees this;
    breakable captures them -> #46253's illegal access at capture_end.
    """
    try:
        from vllm.compilation import breakable_cudagraph as bc
    except ImportError:
        return

    def _begin_segment(self) -> None:
        assert not self._capturing
        import torch
        g = torch.cuda.CUDAGraph()
        if self.pool is not None:
            g.capture_begin(pool=self.pool, capture_error_mode="thread_local")
        else:
            g.capture_begin(capture_error_mode="thread_local")
        self._current_graph = g
        self._capturing = True

    bc.BreakableCUDAGraphCapture._begin_segment = _begin_segment
    print("[m3_port_plugin] thread-local capture mode armed (NCCL-safe capture_error_mode)", flush=True)



def _patch_compile_safe_ar():
    """M3_COMPILE_SAFE_AR=1: replace fused_allreduce_gemma_rms_norm with its
    own fallback path only. The flashinfer one-shot probe (_can_use_flashinfer)
    calls lru_cache-wrapped config helpers at TRACE time -> dynamo
    "can't handle functions not implemented in python". On this fabric the
    probe always returns False anyway (no NVSwitch workspace), so skipping it
    is numerically identical and fully traceable (all_reduce is a registered
    vllm custom op).
    """
    import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as m
    from vllm.distributed import (get_tensor_model_parallel_world_size,
                                  tensor_model_parallel_all_reduce)

    def fallback_only(hidden_states, residual, norm):
        if get_tensor_model_parallel_world_size() == 1:
            return norm(hidden_states, residual)
        reduced = tensor_model_parallel_all_reduce(hidden_states)
        return norm(reduced, residual)

    m.fused_allreduce_gemma_rms_norm = fallback_only
    # the model module imported the symbol directly — rebind there too
    try:
        import vllm.models.minimax_m3.nvidia.model as mm
        if hasattr(mm, "fused_allreduce_gemma_rms_norm"):
            mm.fused_allreduce_gemma_rms_norm = fallback_only
    except ImportError:
        pass
    print("[m3_port_plugin] compile-safe AR: fused_allreduce_gemma_rms_norm -> traceable fallback", flush=True)

def register():
    _patch_spawn_semrace()
    _patch_flashinfer_norm()
    # Load the tool/reasoning parser plugin on EVERY rank: headless workers
    # validate --reasoning-parser at config time but never process the
    # API-server-only --*-parser-plugin flags -> KeyError m3_mmthink.
    _parser_file = "/cache/huggingface/m3port/m3_tool_parser_plugin.py"
    if os.path.exists(_parser_file):
        import importlib.util
        _spec = importlib.util.spec_from_file_location("m3_parsers", _parser_file)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["m3_parsers"] = _mod  # registry lazily re-imports by name
        try:
            _spec.loader.exec_module(_mod)
            print("[m3_port_plugin] parser plugin loaded on this rank (minimax_m3_xml + m3_mmthink)", flush=True)
        except Exception as e:
            print(f"[m3_port_plugin] parser plugin load FAILED: {e}", flush=True)
    if os.environ.get("M3_COMPILE_SAFE_AR") == "1":
        _patch_compile_safe_ar()
    if os.environ.get("M3_CG_THREADLOCAL_CAPTURE") == "1":
        _patch_threadlocal_capture()
    if os.environ.get("M3_CG_CAPTURE_BARRIER") == "1":
        _patch_capture_barrier()
    # M3_CG_EAGER_BREAK=0 -> STOCK breakable-cudagraph behavior (collectives
    # captured in-graph). tonyd2wild's 4x-Spark rig captures+replays fine stock;
    # our June crash may have been caused by this very patch. Default 1 (legacy).
    if os.environ.get("M3_CG_EAGER_BREAK", "1") != "0":
        _patch_breakable_allreduce()
    else:
        print("[m3_port_plugin] M3_CG_EAGER_BREAK=0 — stock breakable cudagraph (no eager-break patch)", flush=True)
    # ONECOMP_PATH (set in recipe env) is consumed by m3_quant/m3_official_loader
    # to import vllm_plugins.*. Their own dir is on PYTHONPATH (this shim dir).
    import m3_quant            # noqa: F401 -> registers "autoround_mixed"
    # M3_TEXT_ONLY=1 -> register the text-only CausalLM loader (no vision tower:
    # faster load, less memory, and dodges the dev197 flashinfer/CUTLASS-DSL ViT
    # autotune ICE). Otherwise the VL (vision+language) loader. The text path is
    # the one that matters for decode-throughput work.
    if os.environ.get("M3_TEXT_ONLY") == "1":
        import m3_official_loader  # noqa: F401 -> registers CausalLM (at import)
        _which = "text-only CausalLM (m3_official_loader)"
    else:
        import m3_vl_loader        # noqa: F401 -> registers VL loader
        _which = "VL vision+language (m3_vl_loader)"
    print(f"[m3_port_plugin] registered autoround_mixed + {_which} "
          f"(ONECOMP_PATH={os.environ.get('ONECOMP_PATH')})", flush=True)
