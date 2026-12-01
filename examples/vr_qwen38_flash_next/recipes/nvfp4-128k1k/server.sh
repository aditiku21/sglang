#!/usr/bin/env bash
# Reproduction script for Qwen 3.8 Flash Next on Vera Rubin with SGLang (lmsysorg/sglang:nightly-cu134-20261122-3117f58). Required environment:
#   RUN_DIR          writable directory for this run (logs, aiperf artifacts, HF module cache), created by scripts/run_point.sh
#   HF_HUB           Hugging Face hub cache that holds the checkpoint snapshot (mounted read-only into the container)
#   MODEL            checkpoint snapshot directory inside HF_HUB (default: $HF_HUB/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/fc694b54fb0174e0913e6adf86691ef85a4ead47)
RUN_DIR=${RUN_DIR:?}; HF_HUB=${HF_HUB:?}; MODEL=${MODEL:-$HF_HUB/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/fc694b54fb0174e0913e6adf86691ef85a4ead47}
# Single-GPU SGLang server (GPU 0, port 8000), max server concurrency 128
set -euo pipefail
export HF_HOME=$RUN_DIR/slot0/hf_cache
export HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$RUN_DIR/slot0/hf_modules
export CUDA_VISIBLE_DEVICES=0
export SGLANG_ENABLE_FLASHINFER_GEMM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=1
exec python3 -m sglang.launch_server --model-path $MODEL \
  --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 \
  --kv-cache-dtype fp8_e4m3 --qsa-indexer-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 \
  --linear-attn-decode-backend flashinfer --linear-attn-prefill-backend flashinfer \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill breakable \
  --trust-remote-code --mem-fraction-static 0.9 \
  --max-running-requests 128 --cuda-graph-max-bs-decode 128 \
  --chunked-prefill-size 32768 --max-prefill-tokens 32768 --context-length 133120 \
  --disable-radix-cache --stream-interval 100 --moe-runner-backend flashinfer_cutedsl --cuda-graph-max-bs-prefill 16384
