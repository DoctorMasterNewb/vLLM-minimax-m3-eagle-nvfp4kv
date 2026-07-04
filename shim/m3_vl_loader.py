# SPDX-License-Identifier: Apache-2.0
"""VL (multimodal) loader: load our AutoRound 3.2bit checkpoint into the OFFICIAL
vLLM MiniMaxM3SparseForConditionalGeneration (vision + language), cross-node.

Unlike m3_official_loader (text-only CausalLM), this keeps the VISION tower.
The checkpoint (transformers MiniMax-M3-VL export) conveniently ships vision in
BOTH namings: transformers `model.vision_tower.*` AND vLLM-native
`vision_tower.vision_model.*` (515 tensors each). We keep the vLLM-named copy
(loads via the model's native hf_to_vllm_mapper) and skip the transformers copy.

Mapping (ours -> what the VL model's AutoWeightsLoader+native mapper expect):
  LANGUAGE  model.language_model.X        -> language_model.model.X'  (+ dequant)
            model.language_model.lm_head. -> language_model.lm_head.
  VISION    vision_tower.vision_model.*   -> pass through (native mapper does mlp.fc->fc;
                                             q/k/v packed into qkv_proj by the model)
            patch_merge_mlp.*             -> pass through (native -> vision_tower.patch_merge_mlp.)
            model.multi_modal_projector.linear_* -> multi_modal_projector.linear_*  (native -> vision_tower.*)
  SKIP      model.vision_tower.*  (transformers dup), model.multi_modal_projector.merge_linear_*, mtp.*

Language dequant is identical to m3_official_loader: q/k/v_proj de-quant to bf16
(fused with the bf16 indexer), fused gate_up split into quantized gate/up shards.
"""
import os
import re
import sys

import torch

sys.path.insert(0, os.environ.get("ONECOMP_PATH", "OneCompression"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vllm.logger import init_logger
from vllm.model_executor.models.registry import ModelRegistry
from vllm_plugins.gptq.mixed_moe import gptq_v1_dequant

logger = init_logger(__name__)

LM = "language_model.model."   # vLLM VL language-model param prefix


def _translate_layer(rest: str) -> str:
    """Part after `layers.N.` : ours -> official CausalLM (same as text loader)."""
    rest = re.sub(r"^self_attn\.indexer\.", "self_attn.index_", rest)
    m = re.match(r"^mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(.+)$", rest)
    if m:
        role = {"gate": "w1", "up": "w3", "down": "w2"}[m.group(2)]
        return f"block_sparse_moe.experts.{m.group(1)}.{role}.{m.group(3)}"
    if rest == "mlp.gate.e_score_correction_bias":
        return "block_sparse_moe.e_score_correction_bias"
    if rest == "mlp.gate.weight":
        return "block_sparse_moe.gate.weight"
    if rest.startswith("mlp.shared_experts."):
        return "block_sparse_moe." + rest[len("mlp."):]
    return rest


def _translate_key(key: str):
    """ours -> VL param name; None => skip."""
    # skip transformers-naming vision duplicate + projector merge_linear + mtp
    if key.startswith("model.vision_tower."):
        return None
    if key.startswith("model.multi_modal_projector.merge_linear"):
        return None
    if key.startswith("mtp") or ".mtp." in key:
        return None
    # vLLM-named vision + patch_merge: pass through (native mapper finishes naming)
    if key.startswith("vision_tower.") or key.startswith("patch_merge_mlp."):
        return key
    # projector: strip model. so native prefix-mapper -> vision_tower.multi_modal_projector.
    if key.startswith("model.multi_modal_projector."):
        return "multi_modal_projector." + key[len("model.multi_modal_projector."):]
    # language
    if key.startswith("model.language_model.lm_head."):
        return "language_model.lm_head." + key[len("model.language_model.lm_head."):]
    if key.startswith("language_model.lm_head."):
        return key
    if key.startswith("lm_head."):                 # bare top-level lm_head in ckpt
        return "language_model." + key             # -> language_model.lm_head.X
    if key.startswith("model.language_model.embed_tokens."):
        return LM + "embed_tokens." + key[len("model.language_model.embed_tokens."):]
    if key.startswith("model.language_model.norm."):
        return LM + "norm." + key[len("model.language_model.norm."):]
    m = re.match(r"^model\.language_model\.layers\.(\d+)\.(.+)$", key)
    if m:
        return f"{LM}layers.{m.group(1)}." + _translate_layer(m.group(2))
    logger.warning("m3_vl_loader: skipping unrecognized key %s", key)
    return None


_DEQUANT_ATTN = re.compile(r"\.self_attn\.(q_proj|k_proj|v_proj)$")


def _is_fused_gateup(modpath: str) -> bool:
    return modpath.endswith(".mlp.gate_up_proj") or modpath.endswith(".shared_experts.gate_up_proj")


def _emit_dequant(modpath: str, parts: dict):
    qw, qz, sc = parts["qweight"], parts["qzeros"], parts["scales"]
    if modpath.endswith((".q_proj", ".k_proj", ".v_proj")):
        out_f = sc.shape[1]
        bits = (qz.shape[1] * 32) // out_f
        in_f = (qw.shape[0] * 32) // bits
        w = gptq_v1_dequant(qw, sc, qz, in_f, out_f, bits).to(torch.bfloat16)
        yield _translate_key(modpath + ".weight"), w
        return
    I = sc.shape[1] // 2
    zh = qz.shape[1] // 2
    base = _translate_key(modpath + ".weight").replace("gate_up_proj.weight", "")
    for role, ws, zs in (
        ("gate_proj", slice(0, I), slice(0, zh)),
        ("up_proj", slice(I, None), slice(zh, None)),
    ):
        yield base + role + ".qweight", qw[:, ws].contiguous()
        yield base + role + ".scales", sc[:, ws].contiguous()
        yield base + role + ".qzeros", qz[:, zs].contiguous()


def translate_and_dequant(weights):
    buf: dict[str, dict] = {}
    for name, w in weights:
        modpath, _, suffix = name.rpartition(".")
        if (suffix in ("qweight", "qzeros", "scales")
                and modpath.startswith("model.language_model.")
                and (_DEQUANT_ATTN.search(modpath) or _is_fused_gateup(modpath))):
            d = buf.setdefault(modpath, {})
            d[suffix] = w
            if len(d) == 3:
                yield from _emit_dequant(modpath, d)
                del buf[modpath]
            continue
        tk = _translate_key(name)
        if tk is not None:
            yield tk, w
    if buf:
        raise RuntimeError(f"m3_vl_loader: incomplete GPTQ tensors for {list(buf)}")


def register():
    from vllm.models.minimax_m3 import MiniMaxM3SparseForConditionalGeneration as _VL

    class MiniMaxM3SparseForConditionalGeneration_OurQuant(_VL):
        def load_weights(self, weights):
            return super().load_weights(translate_and_dequant(weights))

    ModelRegistry.register_model(
        "MiniMaxM3SparseForConditionalGeneration",
        MiniMaxM3SparseForConditionalGeneration_OurQuant,
    )
    logger.info("m3_vl_loader: registered VL (vision+language) key-translating loader")


register()
