# T12: profile of the LoRA training run

Qwen3-8B, LoRA r=16, one Modal A100 80 GB, 164 episodes of ~38k
tokens, batch 1 x 8 accumulation (`modal_train.py`,
`profile_train.py`). Tables are `train_profile_report.py`'s output.

**The run is in two parts.** The first was cancelled during step 39
of 41: the laptop that launched it lost its network, and Modal's
client cancelled the job although it was started with `--detach`.
The second continued from the adapter saved at step 30 (same data
order and learning rates, but AdamW's state was not saved and
started from zero). The tables below are the first part: steps
1-38 plus 5 micro-batches, with the `torch.profiler` window at the
end of step 2. Its `metrics.json` was never written;
`train_run/metrics_1-38.json` is rebuilt from the step log.

**What limits it**

- The GPU is kept busy (98% utilization; 0.1 s idle in the 71 s
  profiled window), so data loading and the host are not the limit.
- Attention over 38k tokens is 45% of kernel time, matrix
  multiplies 33%.
- Checkpoint recompute is 27% of every step. Peak memory is 43 of
  80 GB, so checkpointing only some layers could trade free memory
  for speed. Not tried.
- MFU is 32.9% (46.3% counting recompute).

The profiler turns off checkpointing's early stop so recompute is
measured whole; an unprofiled run is slightly faster.

**The resumed part tracks the first**

| step | 31 | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 | 40 | 41 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first run | .0117 | .0125 | .0145 | .0099 | .0097 | .0099 | .0100 | .0081 | - | - | - |
| resumed | .0117 | .0122 | .0138 | .0091 | .0091 | .0092 | .0094 | .0075 | .0079 | .0101 | .0062 |

W&B (`hpml-projects/assetopsgym`): `kb1r5m1p` (steps 1-38),
`wj6n6njk` (steps 31-41), `xxmkcsed` (test seeds).

## Throughput and MFU

| metric | value |
|---|---|
| optimizer steps | 38 (x 8 micro-batches) |
| training wall (all micro-batches) | 120.1 min |
| mean optimizer step | 186.5 s |
| tokens / s (all) | 1,639 |
| trained tokens / s | 459 |
| model TFLOP / micro-batch (mean) | 2,390 |
| **MFU** (model FLOPs, no recompute) | **32.9%** |
| HFU (incl. recompute) | 46.3% |
| optimizer step (clip + AdamW, LoRA only) | 28 ms |

## Step time by phase (CUDA events)

| phase | ms / micro-batch | share |
|---|---|---|
| forward | 6,311 | 27.1% |
| loss (lm_head + CE) | 76 | 0.3% |
| recompute (layers) | 6,227 | 26.7% |
| recompute (lm_head) | 51 | 0.2% |
| backward | 10,642 | 45.7% |
| optimizer | 3 | 0.0% |
| host / sync gap | 1 | 0.0% |
| **total (wall)** | **23,312** | 100% |

Unprofiled micro-batches: 306, mean 38,203 tokens, 23.31 s. Profiled window: 2 micro-batches, 38,452 tokens, 23.66 s.

## Memory

| memory | GiB |
|---|---|
| bf16 weights + LoRA after load | 15.4 |
| steady allocated between micro-batches (+ grads, Adam state) | 16.8 |
| peak allocated (activations of a micro-batch) | 43.1 |
| peak reserved by the caching allocator | 56.7 |

## GPU (nvidia-smi)

| nvidia-smi, 1 Hz, while training | mean | min | max |
|---|---|---|---|
| utilization % | 98 | 0 | 100 |
| power W | 391 | 71 | 496 |
| SM clock MHz | 1,309 | 1,155 | 1,410 |
| memory used GiB | 57 | 16 | 57 |

7298 samples.

## Kernels (torch.profiler window)

Window: 70.9 s of GPU time line, kernels busy 99.9% of it (0.10 s idle).

| kernel class | GPU s | share |
|---|---|---|
| GEMM (cuBLAS) | 23.53 | 33.2% |
| attention backward (flash) | 18.10 | 25.6% |
| attention forward (flash) | 13.73 | 19.4% |
| elementwise (mul, add, silu, rope...) | 7.30 | 10.3% |
| copies / casts / fills | 4.80 | 6.8% |
| other | 2.47 | 3.5% |
| reductions / norms | 0.73 | 1.0% |
| softmax / cross-entropy | 0.14 | 0.2% |

| top kernels | class | GPU s | share | calls |
|---|---|---|---|---|
| `void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Fl...` | attention backward (flash) | 17.95 | 25.4% | 108 |
| `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 1...` | attention forward (flash) | 13.73 | 19.4% | 216 |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn` | GEMM (cuBLAS) | 9.44 | 13.3% | 1330 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nn` | GEMM (cuBLAS) | 3.19 | 4.5% | 234 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn` | GEMM (cuBLAS) | 3.12 | 4.4% | 218 |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_nn` | GEMM (cuBLAS) | 2.64 | 3.7% | 324 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_cop...` | copies / casts / fills | 2.57 | 3.6% | 2307 |
| `void at::native::unrolled_elementwise_kernel<at::native::CUDAFuncto...` | elementwise (mul, add, silu, rope...) | 2.38 | 3.4% | 1512 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnar...` | elementwise (mul, add, silu, rope...) | 2.19 | 3.1% | 2275 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::bfloa...` | copies / casts / fills | 2.15 | 3.0% | 3483 |

![phases](profile_phases.png)
![kernels](profile_kernels.png)
![gpu](profile_gpu.png)
