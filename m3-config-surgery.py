#!/usr/bin/env python3
"""Reapply M3 AutoRound checkpoint config surgery after a fresh HF download.

Idempotent. Run on EACH node after `hf download aquaman164/MiniMax-M3-AutoRound-3.2bit-longctx`.
What it does (see sparkbrain wiki/models/minimax.md "Config surgery"):
  1. quantization_config.quant_method: "auto-round" -> "autoround_mixed" (shim-registered method)
  2. Bake FORCE attrs top-level AND under text_config (VL arch reads text_config;
     --hf-overrides only reaches top-level)
"""
import json, glob, sys, os

FORCE = {
    "hidden_act": "swigluoai", "swiglu_alpha": 1.702, "swiglu_beta": 1.0,
    "swiglu_limit": 7.0, "rope_theta": 5000000.0, "partial_rotary_factor": 0.5,
    "rotary_dim": 64, "head_dim": 128, "use_gemma_norm": True, "use_qk_norm": True,
    "qk_norm_type": "per_head", "dense_intermediate_size": 12288,
    "shared_intermediate_size": 3072, "n_shared_experts": 1,
    "scoring_func": "sigmoid", "use_routing_bias": True, "routed_scaling_factor": 2.0,
}

pats = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--aquaman164--MiniMax-M3-AutoRound-3.2bit-longctx/snapshots/*/config.json"))
if not pats:
    sys.exit("no snapshot config.json found — download not finished?")
for p in pats:
    with open(p) as f:
        c = json.load(f)
    changed = []
    qc = c.get("quantization_config", {})
    if qc.get("quant_method") != "autoround_mixed":
        qc["quant_method"] = "autoround_mixed"
        changed.append("quant_method")
    c.update({k: v for k, v in FORCE.items()})
    tc = c.setdefault("text_config", {})
    for k, v in FORCE.items():
        if tc.get(k) != v:
            tc[k] = v
            changed.append(f"text_config.{k}")
    # HF snapshots are symlinks into blobs/ — write through, keep the link intact
    with open(p, "w") as f:
        json.dump(c, f, indent=2)
    print(f"{p}: patched ({', '.join(changed) or 'already clean'})")
