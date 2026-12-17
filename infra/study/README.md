# Serving & GPU Experiment Runbook

Settings and commands for both the completed 30-batch serving study
(`2026-12-11`) and the extended ~8.5 GPU-hour follow-up blocks on
`rohan/gpu-experiments`.

## Completed 30-batch study (`default`, `fp8`, `nocache`)

Qwen/Qwen3-8B on vLLM 0.32.0 (PyPI build), one spot A100 40 GB on
GCP, gym and agent on a laptop:

| file | change | streams | reps |
|---|---|---|---|
| `default.args` | BF16 KV, prefix cache on | 1 4 8 12 16 | 3 |
| `fp8.args` | `--kv-cache-dtype fp8` | 8 12 16 | 3 |
| `nocache.args` | `--no-enable-prefix-caching` | 1 4 | 3 |

## Follow-up runs (2026-12-16)

Kernel profiles, a same-session anchor, the FlashInfer
de-confound, fp8 at 1 and 4 streams and the HF `generate()`
baseline. The commands, in order, are section 4 of
`HANDOFF_GPU_RUNS.md` (repo root, untracked). What each file is:

| file | what |
|---|---|
| `flashinfer_bf16.args` | default flags + `--attention-backend FLASHINFER` |
| `hf.env`, `hf.args` | `infra/hf_serve.py`: one request at a time |
| `hf_prof.args` | the same, tracing two requests' GPU kernels |
| `lora_*.args`, `thinking_*.args`, `train_80g.env` | T12 LoRA (deferred) |

vLLM 0.32.0 reads neither `VLLM_ATTENTION_BACKEND` nor
`VLLM_TORCH_PROFILER_DIR`. The backend is the
`--attention-backend` flag; the profiler is switched on by
`TORCH_PROFILER_DIR` in the env file, which `infra/serve.sh`
turns into `--profiler-config` flags. `infra/profile_gpu.sh`
takes a 45 s trace two minutes into a batch and
`infra/kernel_table.py` prints where the GPU's time went.

A sweep's repetitions rerun the same (variant, seed) cells, so
`infra/study_table.py --pair` compares cell means and reports
`rep_sd`, the score's spread over a cell's repetitions.
