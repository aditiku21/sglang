# Known issues

Engine notes for anyone extending these runs.

1. **Multi-GPU attention data-parallel with expert parallel crashes in this image.** Layouts such as `--tp 4 --attn-dp-size 4 --ep-size 4` fail on the first batch with `CUDA error: invalid argument` in the FlashInfer kernel `grouped_gemma_rmsnorm`. Fixed upstream (sgl-project/sglang PR #52074, one line in `python/sglang/kernels/jit/csrc/elementwise/grouped_gemma_rmsnorm.cuh`); use a newer nightly or bind-mount the fixed file. This recipe uses single-GPU servers.
2. **Speculative decoding (MTP) is not used.** Draft acceptance is poor on random fixed-length prompts, and the draft plus Mamba-state cache takes KV memory at high concurrency.
3. **`--enable-torch-compile` is not supported for this model in this build.** It fails with `NotImplementedError` (NVFP4) or a CUDA-graph capture failure (FP8).
4. **64k-token prefill chunks can run out of memory** at GPU memory fraction 0.90 with a single-GPU server at high concurrency. Keep the 32k chunk used here, or lower the memory fraction.
5. **Startup:** allow several minutes for the server to become healthy (weight loading and CUDA-graph capture); `job.sbatch` waits up to 25 minutes.
