# HPML Final Project: AssetOpsGym (Profiling and Optimizing Closed-Loop LLM Agent Rollouts for Industrial Asset Operations)

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 33
- **Team Name (optional):** AssetOpsGym
- **Members:**
  - Farhaan Siddiqui (fs2872, GitHub: [@fsiddiqui2](https://github.com/fsiddiqui2)): profiling harness, parallel rollout runner, LoRA corrections round
  - Rohan Timmaraju (rt2970, GitHub: [@r-timmaraju](https://github.com/r-timmaraju)): GCP A100 automation, FP8 optimization, serving studies and kernel profiling, W&B report
  - Eusebiu-Rares Balasescu (eb3591, GitHub: [@Euraba](https://github.com/Euraba)): gym environment (OpenEnv server, chiller simulator, alerts, work orders), vLLM serving on GCP, W&B setup
  - Astrid Teo (st3750, GitHub: [@astridteo-gif](https://github.com/astridteo-gif)): scenario suite and scoring, agent harness and evaluation, per-agent profiling

### Contribution Statements

- **Farhaan Siddiqui:** I built the span profiler and the parallel rollout runner (`profiling.py`, `rollouts.py`) that every measurement in this project uses, and worked on the scenario suite and score (`server/scenarios.py`). I ran the LoRA corrections round that took the tool-loop agent from −0.11 to 0.79 on the same 30 test episodes. I led the measurement and the LoRA optimization/training.
- **Rohan Timmaraju:** I automated the A100 serving VM on GCP (`infra/gcp.sh`, `infra/serve.sh`, `infra/study/`) and ran the serving study: the concurrency sweep, the FP8 KV cache, the FlashInfer control, the Hugging Face baseline and the PyTorch Profiler and Nsight kernel traces (`infra/sweep.sh`, `infra/profile_gpu.sh`, `infra/study_table.py`, `infra/kernel_table.py`). I ran the paired score checks, including FP8 on the LoRA agent, and wrote the W&B report. I led the bottleneck, hypothesis, optimization and re-measurement steps for serving.
- **Eusebiu-Rares Balasescu:** I built the gym environment under `server/`: the OpenEnv server, the deterministic chiller simulator, alerts, work orders and the CouchDB mirror that the unmodified AssetOpsBench servers read. I set up vLLM serving on GCP, the W&B project and the one-container Docker image. I led the baseline and the environment every rollout runs in.
- **Astrid Teo:** I built the scenario suite and scoring, and the agent harnesses and their held-out evaluation (`drift_check_agent.py`, `search_agent.py`, `infra/t9.sh`, `T9_RESULTS.md`). I profiled where each agent's time and tokens go (`T10_RESULTS.md`), which showed the bottleneck moving from GPU serving to environment I/O under the code-assisted harness. I led the quality-validation step for agents.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/fsiddiqui2/AssetOpsGym |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/hpml-projects/assetopsgym |
| Final report | [`deliverables/Team33_HPML_Final_Report.pdf`](deliverables/Team33_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team33_HPML_Final_Presentation.pptx`](deliverables/Team33_HPML_Final_Presentation.pptx) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

Industrial operations agents monitor equipment such as chillers and HVAC units over weeks of sensor telemetry and decide when to investigate alarms, suppress noise, or dispatch maintenance. Existing single-turn benchmarks like AssetOpsBench cannot capture this feedback loop or support closed-loop training such as imitation learning and reinforcement learning. AssetOpsGym is an OpenEnv environment that connects a deterministic 60-day chiller simulator to the unmodified AssetOpsBench MCP servers and scores agents on operational outcomes (downtime, failures, and false dispatches). Running these multi-week episodes dominates the cost of both evaluating and training agents: one zero-shot episode makes about 48 LLM requests with an average prompt length of 22.5k tokens per request, so 1,000 episodes take nearly 22 GPU-hours.

We target **both** inference and training, with most of the work on **inference**: rollout throughput of Qwen3-8B serving on one A100 40 GB. The bottlenecks we set out to address are **memory bandwidth** (weight reads at one stream) and **memory capacity and bandwidth of the KV cache** (at high concurrency). We also profile and speed up the LoRA fine-tuning run that produced our best tool-loop policy.

---

## 2. Model and Setup

- **Model:** Qwen3-8B (8.2B parameters, 16.4 GB BF16 weights), thinking off, temperature 0, 40,960-token context; a rank-16 LoRA adapter for the fine-tuned agent.
- **Framework:** vLLM 0.32.0 with the Hermes tool-call parser for serving; OpenEnv 0.10 for the gym; PyTorch with PEFT for LoRA training; Hugging Face `generate()` as an outside reference.
- **Dataset:** none external. The simulator generates all telemetry on the fly; the evaluation suite is ten scenarios, fully deterministic given the scenario and seed (development seeds 1000 and up, test seeds 2000–2019). The LoRA training data is 164 expert episodes generated in the gym.
- **Changes from the upstream implementation:** none to vLLM, the model weights or AssetOpsBench. The gym is our own code; it serves the work-order writes itself and reads through the unmodified AssetOpsBench IoT and work-order MCP servers.
- **Hardware:** serving on 1x NVIDIA A100 40 GB (GCP `a2-highgpu-1g`, CUDA 12.9, driver 580); LoRA training on 1x A100 80 GB. The gym and the client runner run on a host machine connected through an IAP tunnel.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** one episode at a time (N=1), default vLLM flags (prefix caching on, BF16 KV cache): **45.8 ± 4.3 rollouts per GPU-hour**, 50.5 generated tokens/s.
- **Bottleneck:**
  - **At N=1, memory bandwidth on weight reads.** vLLM decode is 78.2% of episode wall time (prefill 5.3%, environment 7.7%). Each decode pass reads nearly all 16.4 GB of weights, which takes at least 10.5 ms at the A100's 1,555 GB/s; Nsight measures 15.2 ms of kernel time per pass. Linear-layer GEMMs are 75.4% of GPU kernel time, attention 19.1%.
  - **At high concurrency, KV-cache capacity and bandwidth.** One BF16 cached token takes 144 KiB, and the cache holds 139,552 tokens, about six conversations of 22.5k tokens. At N=16 the prefix-cache hit rate falls from 98% to 58.5–77.8%, queue wait rises to 6.7–12.1 s, and attention grows to 66–69% of kernel time at N=12. `nvidia-smi` still reports 99.5% utilization, because recomputing evicted prefixes keeps the GPU busy.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| H1: almost all prompt tokens are a repeated prefix, so the prefix cache is doing most of the prefill work | Turn prefix caching off (`--no-enable-prefix-caching`) as a negative control | Higher prefill latency and lower throughput at every N | 45.8 → 16.1 rollouts/GPU-h at N=1 (2.8x loss); prefill 0.09 s → 2.56 s |
| H2: batching shares the 16.4 GB weight read across N tokens per pass | Run N ∈ {1, 4, 8, 12, 16} episodes at once | Peak near N ≈ 6–8, then KV-cache eviction slows it down | 2.6x at N=4, peak 2.8x at N=8, 2.4x at N=12, 1.2x at N=16 |
| H3: an FP8 KV cache halves per-token cache size and read traffic | `--kv-cache-dtype fp8` (capacity 287,040 tokens, 12.8 conversations) | No queueing through N=12 | 270.1 rollouts/GPU-h at N=12 (5.9x), 252.7 tok/s (+61.2 tok/s over FlashInfer+BF16), zero queueing, SD 24.3 vs. 71.2; still 210.5 at N=16 |
| H4: in vLLM 0.32.0 the FP8 flag also switches the attention backend to FlashInfer, and attention is two-thirds of GPU time at N=12 | Control: `--attention-backend FLASHINFER` with a BF16 KV cache at N=12 | Separates the kernel's effect from the cache precision's | 226.5 rollouts/GPU-h (4.9x; 2.03x over default at N=12), 191.5 tok/s (+66.9 tok/s over default); slowest attention kernel 6.4 ms → 3.2 ms per call |
| LoRA training: 27% of step time is checkpoint recomputation, adapter math runs in FP32, and 37 GiB of GPU memory is unused | BF16 LoRA math; cache attention outputs during checkpointing; `torch.compile` on attention and MLP blocks | Faster steps at the same loss | 1.37x faster (1.19x and 1.11x for the first two alone); loss within 0.46% of baseline |

---

## 4. Results Summary

Serving numbers are means over batches of the zero-shot agent on one A100 40 GB (47 batches, 835 episodes, zero errors). "W&B report" in the source column refers to the public [W&B report](https://forge.coreweave.com/wandb/hpml-projects/assetopsgym/reports/AssetOpsGym-serving:-Qwen3-8B-on-vLLM,-A100-40-GB--VmlldzoxODQ0MDIyNw==), whose charts are built directly from the logged runs.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Throughput (rollouts per GPU-hour) | 45.8 ± 4.3 (default, N=1) | 270.1 ± 24.3 (FP8 KV, N=12) | 5.9x | W&B report, throughput table; runs tagged `default`, `fp8` |
| Throughput, FlashInfer with BF16 KV, N=12 | 45.8 ± 4.3 | 226.5 ± 71.2 | 4.9x | W&B report; runs tagged `flashinfer_bf16` |
| Generated tokens per second | 50.5 ± 0.7 (default, N=1) | 252.7 ± 8.7 (FP8, N=12; 191.5 ± 53.9 FlashInfer BF16) | 5.0x (3.8x) | W&B report, throughput table |
| KV-cache capacity (tokens) | 139,552 | 287,040 | 2.1x | vLLM start-up log; W&B report, bottleneck section |
| GPU kernel time per forward pass, N=12 | 177 ms (default) | 34 ms (FP8) | 5.2x lower | W&B report, kernel profiles; artifacts of type `kernel-profile` |
| Task metric: LoRA agent score, N=12, 50 test cells | 0.766 (default) | 0.758 (FP8) | −0.009, t = −0.24; 48 of 50 cells identical | W&B report, LoRA section; runs tagged `lora_corrected` |
| Task metric: zero-shot score, 90 paired cells | −0.077 (default) | −0.149 (FP8) | −0.070, t = −2.81 | W&B report, quality section |
| Task metric: zero-shot score, FlashInfer BF16, 20 cells | −0.071 (default) | −0.065 | +0.006, t = 1.45 | W&B report, quality section |
| LoRA agent throughput, N=12 | 49.1 (default) | 78.4 (FP8) | 1.60x | W&B report, LoRA section |
| Tool-loop agent score on held-out seeds | −0.06 (zero-shot) | 0.77 (LoRA, corrections round) | +0.83 | [`T9_RESULTS.md`](T9_RESULTS.md); runs tagged `lora_corrected` |
| LoRA training time per micro-batch (A100 80 GB) | 23.3 s (1,639 tok/s) | ~17.0 s | 1.37x faster | Final report, Section IV-F |
| LoRA training GPU kernel time per micro-batch | 22.9 s | 16.6 s | 1.38x lower | Final report, Section IV-F |

Paired score differences are computed from unrounded cell means.

**Measurement method:** each batch runs the ten base scenarios on seeds 1000 and 1001 (20 episodes; 10 at N=1), with at least three batches per configuration (seven for default at N=12, six for FlashInfer). Rollouts per GPU-hour is completed episodes divided by batch wall time. A span profiler logs wall time per LLM request, environment step and tool call; vLLM's Prometheus metrics give queue, prefill and decode time and the prefix-cache hit rate; `nvidia-smi` is sampled once a second. Kernel breakdowns are 45 s PyTorch Profiler and Nsight Systems windows taken two minutes into a batch, on separate server runs so profiling never distorts a throughput batch. Score checks compare the same (scenario, seed) cells and use paired t-statistics.

**Headline result (one sentence):** Running 12 episodes at once with the FlashInfer attention backend and an FP8 KV cache raises Qwen3-8B rollout throughput on one A100 40 GB from 45.8 to 270.1 rollouts per GPU-hour (5.9x), with no measurable score change for our fine-tuned LoRA agent (48 of 50 test cells identical).

---

## 5. Repository Structure

The package is flat: the repository root is the `assetopsgym` Python package.

```
.
├── README.md
├── LICENSE
├── pyproject.toml, uv.lock   # pinned versions used for the reported results
├── Dockerfile                # one container: CouchDB, the gym, the AssetOpsBench servers
├── openenv.yaml              # OpenEnv manifest and the agent's tool list
├── server/                   # the gym: simulator, alerts, work orders, score, CouchDB mirror
├── agent.py                  # zero-shot tool-loop agent (the serving study's workload)
├── drift_check_agent.py, expert_agent.py, search_agent.py, memory_agent.py,
│   reflect_agent.py, plan_execute.py, claude_agent.py   # other agents and harnesses
├── rollouts.py               # runs N episodes at once; rollouts per GPU-hour; W&B run per batch
├── profiling.py, profile_report.py   # span profiler and its tables
├── infra/
│   ├── gcp.sh, vm-startup.sh, serve.sh   # GPU VM and vLLM server
│   ├── study/                # one .args file per reported serving configuration
│   ├── sweep.sh              # the study's batches against one server
│   ├── profile_gpu.sh, kernel_table.py   # PyTorch Profiler and Nsight traces
│   ├── study_table.py        # throughput table and paired score checks
│   ├── hf_serve.py           # Hugging Face generate() reference server
│   └── t9.sh, t12.sh         # held-out agent evaluation; LoRA data and evaluation
├── t12/                      # LoRA: build_sft.py, train_lora.py, keep_think.py
├── tests/                    # anchors, simulator, tools, profiling, infra checks
├── T9_RESULTS.md, T10_RESULTS.md, T12_RESULTS.md   # agent evaluation and profiling notes
├── docs/environment.md       # the gym in detail: tools, score, scenarios, layout
├── results/figures/          # figures used in this README
└── deliverables/             # final report PDF and presentation
```

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/fsiddiqui2/AssetOpsGym.git
cd AssetOpsGym
uv sync --extra agent --extra dev --extra profile
```

The gym needs CouchDB and an AssetOpsBench checkout beside it (`AOB_DIR`, default `../AssetOpsBench`, with `uv sync` done there). Either start CouchDB from that checkout, or use the one-container image, which holds all three:

```bash
docker compose -f ../AssetOpsBench/src/couchdb/docker-compose.yaml up -d
```

```bash
docker build -t openenv-assetopsgym . && docker run --rm -p 8000:8000 -e MAX_CONCURRENT_ENVS=16 openenv-assetopsgym
```

**Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/); for serving, vLLM 0.32.0 on CUDA 12.x and a GPU with at least 40 GB memory; for LoRA training, a GPU with 80 GB. `infra/gcp.sh` needs a `gcloud` project with A100 quota.

### 6.2 Data

There is no dataset to download. The simulator generates each episode's telemetry from the scenario and seed, and writes it to that episode's own CouchDB database as simulated time advances. The LoRA training data is generated in the gym (no GPU):

```bash
infra/t12.sh teacher
```

### 6.3 Baseline and Optimized Runs

Start the model server (one configuration per start; add `VLLM_API_KEY=<a secret of yours>` to `infra/study/serve.env` first), open the tunnel, and start the gym, each in its own terminal:

```bash
MACHINE=a2-highgpu-1g ACCEL=nvidia-tesla-a100 VM=aog-a100 SERVE_ENV=infra/study/serve.env SERVE_ARGS=infra/study/default.args infra/gcp.sh up spot
```

```bash
VM=aog-a100 infra/gcp.sh tunnel
```

```bash
MAX_CONCURRENT_ENVS=16 uv run server
```

Then run the batches, with `OPENAI_API_KEY` set to the server's key. The baseline is the default configuration at one stream; the same command sweeps 1, 4, 8, 12 and 16 streams, three batches each:

```bash
GPU="A100 40 GB" infra/sweep.sh curve
```

For an optimized configuration, restart the server with its file from `infra/study/` (`fp8.args`, `flashinfer_bf16.args`, `nocache.args`) and name it:

```bash
VM=aog-a100 SERVE_ENV=infra/study/serve.env SERVE_ARGS=infra/study/fp8.args infra/gcp.sh serve
```

```bash
CONFIG=fp8 SERVING="--kv-cache-dtype fp8" GPU="A100 40 GB" infra/sweep.sh curve
```

Each batch writes `outputs/final/<config>/<batch>/` and one W&B run. `infra/study/README.md` lists every configuration.

### 6.4 Evaluation

The throughput table, and the paired score check between two configurations:

```bash
uv run python infra/study_table.py outputs/final
```

```bash
uv run python infra/study_table.py outputs/final --pair default fp8 --levels 1 4 8 12 16
```

Held-out agent evaluation (tool loop, memory, search and the scripted references on test seeds), and the LoRA agent, served with `infra/study/lora_bf16.args` or `lora_fp8.args` and the adapter at `/opt/lora` on the VM:

```bash
infra/t9.sh
```

```bash
infra/t12.sh eval
```

### 6.5 Profiling

Kernel traces are taken on a server started with `TORCH_PROFILER_DIR` (PyTorch Profiler) or `NSYS_SESSION` (Nsight Systems) set in `infra/study/serve.env`, one at a time:

```bash
infra/profile_gpu.sh torch fp8_n12 12
```

```bash
infra/profile_gpu.sh nsys fp8_n12 12
```

```bash
uv run python infra/kernel_table.py outputs/profiles/torch_*
```

The PyTorch Profiler traces open in https://ui.perfetto.dev. The traces behind the reported kernel numbers are stored as W&B artifacts of type `kernel-profile`. The rollout-side profile (LLM vs. environment time, per stage) comes from:

```bash
uv run python -m assetopsgym.profile_report outputs/final/default/envs1-rep1
```

### 6.6 Quickstart: Headline Result

With the server, tunnel and gym up as in 6.3, these commands reproduce the two ends of the headline result (about 1.5 hours on one A100 40 GB, including the VM's first boot):

```bash
GPU="A100 40 GB" LEVELS=1 infra/sweep.sh curve
```

```bash
VM=aog-a100 SERVE_ENV=infra/study/serve.env SERVE_ARGS=infra/study/fp8.args infra/gcp.sh serve
```

```bash
CONFIG=fp8 SERVING="--kv-cache-dtype fp8" GPU="A100 40 GB" LEVELS=12 infra/sweep.sh curve
```

```bash
uv run python infra/study_table.py outputs/final
```

**Checkpoints:** the base model is [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). The LoRA adapter from the corrections round is [fsiddiqui2/qwen3-8b-assetopsgym-t12-lora-corrected](https://huggingface.co/fsiddiqui2/qwen3-8b-assetopsgym-t12-lora-corrected). The serving study needs no checkpoint of ours.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/hpml-projects/assetopsgym
- **Platform:** Weights & Biases (entity `hpml-projects`, project `assetopsgym`)
- **Run tags:** baseline runs are tagged `baseline` (default flags at one stream), optimized runs `optimized`. Each run also carries its configuration (`default`, `fp8`, `flashinfer_bf16`, `nocache`, `lora_corrected`) and stream count (`envs12`). Runs tagged `demo` or `invalid` are not part of any reported number.
- **Report or saved view:** [AssetOpsGym serving: Qwen3-8B on vLLM, A100 40 GB](https://forge.coreweave.com/wandb/hpml-projects/assetopsgym/reports/AssetOpsGym-serving:-Qwen3-8B-on-vLLM,-A100-40-GB--VmlldzoxODQ0MDIyNw==), which compares the baseline and every optimized configuration.

Each batch is one run with its configuration, score terms and per-request timings, and its episodes and transcripts as an artifact.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** the serving changes do not alter weights or prompts, but a different attention kernel changes floating-point reduction order and FP8 rounds cached keys and values; at temperature 0 one flipped token can change every later tool call. We therefore compare episode scores on matched deterministic cells (same stream count, scenario and seed), averaging each cell over its batches, with a paired t-statistic. FlashInfer with BF16: 18 of 20 cells identical (+0.006, t = 1.45). FP8 on the LoRA agent, 50 held-out test cells at N=12: 48 identical (−0.009, t = −0.24), zero false dispatches. FP8 on the zero-shot agent, 90 cells: −0.070 (t = −2.81).

**Observations:**

- **Concurrency:** 2.8x at N=8, then falling to 1.2x at N=16, because the BF16 KV cache holds about six 22.5k-token conversations and evicted prefixes must be re-prefilled. GPU utilization stays at 99.5% because re-prefill keeps the GPU busy, so the bottleneck only shows up in cache hit rate, queue time, and kernel traces.
- **FlashInfer attention backend:** 4.9x over baseline at N=12 (2.03x over default at N=12; +66.9 tok/s) because its slowest attention kernel takes half the time of FlashAttention's (3.2 ms vs. 6.4 ms per call), which also shortens cache residency. The server completes 712 forward passes in 45 s vs. 270.
- **FP8 KV cache:** 5.9x at N=12 (+61.2 tok/s over FlashInfer+BF16), because it doubles cache capacity (139,552 to 287,040 tokens), halves cache read traffic, and removes queueing; 1,420 forward passes in 45 s. On full-length LoRA episodes it restores cache hits from 60% to 83.0–88.8% and gives 1.60x at the same score.
- **Trade-offs:** FP8 is slower at one stream (37.0 vs. 45.8 rollouts/GPU-h), does not help at N=4, and lowers the zero-shot agent's score by 0.070 (more early stops and false dispatches, which potentially points to FP8 quantization rather than the attention backend). FlashInfer with BF16 is the safer default when behavior must not change; FP8 is preferable for high-concurrency rollouts of a fine-tuned policy once checked on paired cells.
- **What did not work:** raising default BF16 from N=12 to N=16 halved throughput (cache thrashing). Turning prefix caching off cost 2.8x. The first LoRA adapter, trained only on clean expert episodes, scored −0.11 because it never saw how to recover from its own mistakes; training on the expert's recovery turns fixed that (0.79 on those 30 episodes, 0.77 across all 50 test episodes).
- **Limits:** three to seven batches per configuration, on spot-VM sessions days apart with up to 2x batch-to-batch variance; FlashInfer with BF16 was run only at N=12; kernel traces are single 45 s windows; zero-shot episodes end early, so only the LoRA runs exercise full 60-day rollouts. In the LoRA corrections round, training data, update count, and turn weights changed together, and training-loss parity was checked only over four optimizer steps.

![Rollouts per GPU-hour by number of concurrent episodes](results/figures/fig_throughput.png)

![KV-cache bottleneck: prefix-cache hit rate and queue wait under concurrency](results/figures/fig_bottleneck.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Claude Code) | We used agents to help implement much of the infrastructure for the project, as well as setting up cloud infra like Insomnia and GCP scripts. We also used it for debugging, fixing errors/issues, writing scripts for tables, graphs, and figures, and helping improve the clarity of our prose. | `server/`, `tests/`, `infra/`, `.py`/`.sh` files, report/README prose | We reviewed the code and checked the implementations, figures, and graphs by hand. We conducted the optimization reasoning and analysis solely by ourselves from the results. |

Claude models also appear in the project as agents under test (`claude_agent.py`, `claude_plan_execute.py`); that is part of the experiment, not assistance.

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). Two things are not ours and keep their own Apache-2.0 license: AssetOpsBench, which the gym runs beside and does not modify or include, and the Qwen chat template in `infra/qwen25_tools.jinja`.

```bibtex
@misc{team332026hpml,
  title  = {AssetOpsGym: Profiling and Optimizing Closed-Loop LLM Agent Rollouts for Industrial Asset Operations},
  author = {Siddiqui, Farhaan and Timmaraju, Rohan and Balasescu, Eusebiu-Rares and Teo, Astrid},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/fsiddiqui2/AssetOpsGym}
}
```

**Contact:** open a GitHub Issue.
