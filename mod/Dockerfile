# MiniMax-M3 overlay: nvfp4-KV (tonyd2wild phase-2 port) + torch.compile fixes. COPY-only, no rebuild.
# 3-way merged onto dev537 (their base: vllm 4c626633). COPY-only, no rebuild.
# Set to your dev537-era vLLM sm121 image
ARG BASE=sparkrun-eugr-vllm-tf5:latest
FROM ${BASE}
ARG V=/usr/local/lib/python3.12/dist-packages/vllm
COPY nvfp4_kv.py                 $V/models/minimax_m3/common/ops/nvfp4_kv.py
COPY sparse_attn.py              $V/models/minimax_m3/common/ops/sparse_attn.py
COPY sparse_attention.py         $V/models/minimax_m3/common/sparse_attention.py
COPY indexer.py                  $V/models/minimax_m3/common/indexer.py
COPY model.py                    $V/models/minimax_m3/nvidia/model.py
COPY triton_attn.py              $V/v1/attention/backends/triton_attn.py
COPY triton_unified_attention.py $V/v1/attention/ops/triton_unified_attention.py
COPY wmma_decode_m3.py           $V/v1/attention/ops/wmma_decode_m3.py
