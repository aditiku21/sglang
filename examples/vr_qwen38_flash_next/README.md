# Qwen 3.8 Flash Next on Vera Rubin (VR200 NVL72) with SGLang: serving recipe

This folder contains the serving recipe for Qwen 3.8 Flash Next on Vera Rubin: the container image, the checkpoints, the exact SGLang launch command and the benchmark client command for four workloads
(NVFP4 and FP8 checkpoints, each with 8k input / 1k output and 128k input / 1k output tokens).
Everything uses the **unmodified public image** `lmsysorg/sglang:nightly-cu134-20261122-3117f58` and public checkpoints. The recipe is server flags and environment variables only; there are no source patches. Benchmark results are not part of this folder.

## Recipe at a glance

| | |
|---|---|
| Engine image | `lmsysorg/sglang:nightly-cu134-20261122-3117f58` (public, Docker Hub), unmodified |
| Checkpoints | `nvidia/Qwen3.8-Flash-Next-NVFP4` (revision `fc694b54`) and `Qwen/Qwen3.8-Flash-Next-FP8` (revision `7fb48d70`), both public on Hugging Face |
| Server | one single-GPU SGLang server (tensor-parallel size 1) per workload, FP8 KV cache, 32k-token chunked prefill, prefix cache off, no speculative decoding |
| Client | aiperf 0.8.0 and transformers 5.16.0 (PyPI, installed by `client.sh` when it starts); synthetic fixed-length prompts with `ignore_eos`, number of requests = a multiple of the concurrency as set in each `client.sh` (6x for NVFP4 8k/1k, 5x for FP8 8k/1k, 3x for NVFP4 128k/1k, FP8 128k/1k), warm-up = concurrency |
| Correctness check | before the benchmark, `client.sh` asks the server for 17 × 19 with greedy decoding and records whether the answer contains 323 |

## Workloads

| Folder | Workload | Checkpoint | Server and client concurrency |
|---|---|---|---|
| [`nvfp4-8k1k`](recipes/nvfp4-8k1k/) | NVFP4 8k in / 1k out | NVFP4 | 1024 |
| [`nvfp4-128k1k`](recipes/nvfp4-128k1k/) | NVFP4 128k in / 1k out | NVFP4 | 128 |
| [`fp8-8k1k`](recipes/fp8-8k1k/) | FP8 8k in / 1k out | FP8 | 768 |
| [`fp8-128k1k`](recipes/fp8-128k1k/) | FP8 128k in / 1k out | FP8 | 128 |

Settings that differ from the reference server configuration (the complete command is in each folder's `server.sh`):

| Workload | Changes |
|---|---|
| NVFP4 8k/1k | FlashInfer CuTe-DSL MoE kernels (`--moe-runner-backend flashinfer_cutedsl`), fused MoE finalize (`SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=1`), GPU memory fraction 0.90, prefill CUDA graphs up to 16k tokens |
| FP8 8k/1k | DeepGEMM MoE kernels (`--moe-runner-backend deep_gemm`), GPU memory fraction 0.90, prefill CUDA graphs up to 16k tokens |
| NVFP4 128k/1k | none (reference configuration with `--context-length 133120`) |
| FP8 128k/1k | FlashAttention-4 for the full-attention layers (`--attention-backend fa4`), `--context-length 133120` |

## Prerequisites

- Slurm with Pyxis/enroot on Vera Rubin nodes (whole-node allocations, 4 GPUs per node), and internet access from the container for the client's `pip install`, or a pre-built client image.
- A Hugging Face hub cache `<HF_HUB>` on shared storage that holds both snapshots. With `HF_HUB_CACHE=<HF_HUB>`: `hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47` and `hf download Qwen/Qwen3.8-Flash-Next-FP8 --revision 7fb48d708ca6cd8eeed8f4db0433be18af96984f`. The scripts mount the whole hub directory read-only because snapshot files are symlinks into `blobs/`.
- A writable directory `<RUNS>` on shared storage for run directories (logs and aiperf artifacts).

## Run

```bash
export SLURM_ACCOUNT=<account> SLURM_PARTITION=<partition> HF_HUB=<HF_HUB> RUNS=<RUNS>
bash scripts/run_point.sh recipes/nvfp4-8k1k      # one workload: one Slurm job on one node
bash scripts/run_all.sh                           # all four workloads
```

Each `recipes/<workload>/` folder holds `job.sbatch` (submit this), `server.sh` (the SGLang launch) and `client.sh` (aiperf and the correctness check). A run writes `results.jsonl` with one `RESULT` line from aiperf into its run directory.

## Layout

- `recipes/<workload>/`: `job.sbatch`, `server.sh`, `client.sh` for each of the four workloads.
- `scripts/`: `run_point.sh` (submit one workload) and `run_all.sh` (submit all).
- [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md): engine notes for anyone extending the runs.
