# T10 results: where the agents' time and tokens go

Profiles of the T9 test runs (`runs/t9_final`, `runs/t9_exp1`, `runs/t9_exp2`), folded by
`profile_report.py`. Qwen/Qwen3-8B on vLLM, 4 episodes at a time, gym and agent on a laptop.
Only the episodes T9 scores are counted (the latest run per agent, scenario and seed; the
Dec 12 batches that hit the sensor database's "unauthorized" failure are left out).

Serving hardware differs by agent: GCP A100 40 GB for tool_loop, memory and search; RunPod RTX
4090 for drift_check+LLM, rule_check and Plan-Execute. Compare throughput within a GPU, and
time *shares* (LLM % of wall) across them.

## Headline

| agent | T9 score | wall s / ep | LLM % of wall | prompt tokens / ep | rollouts / h |
|---|---|---|---|---|---|
| tool_loop (A100) | -0.06 | 158 | 80 | 837k | 81 |
| memory, window 8 (A100) | -0.07 | 186 | 94 | 450k | 74 |
| search, fixed K=4 (A100) | -0.07 | 171 | 96 | 1,019k | 77 |
| **Plan-Execute** (4090) | -0.36 | 578 | 96 | 392k | 24 |
| rule_check (4090) | 0.24 | 21 | 5 | 831 | 115 |
| drift_check, rule only (no LLM) | 0.88 | 80 | 0 | 0 | 178 |
| **drift_check + LLM** (4090) | **0.89** | 161 | 1 | 677 | 89 |

## Findings

1. **For the LLM-driven agents the model is the bottleneck: 80-96% of each episode's wall time
   is LLM calls.** The environment (simulator, CouchDB, AssetOpsBench tools) is 10-23 s an
   episode; the simulator itself is a few seconds.
2. **Keeping the whole conversation costs tokens, not prefill time.** tool_loop sends ~16k
   prompt tokens per call and ~837k per episode (the prompt grows every turn). vLLM's prefix
   cache hits 96-98% of those tokens, so prefill is only ~5% of server time and decode is ~95%.
   The bounded-memory agent cuts the prompt to ~6.8k per call (2.4x less) but pays for it in
   note-folding calls (7.4 s each, 304 of them).
3. **Plan-Execute is the slowest agent: 578 s and 221 LLM calls per episode, 24 rollouts/h.**
   Its prompts are short (1.8k tokens per call) but it makes ~4x as many calls as tool_loop.
   This is the "before" number for the Plan-Execute baseline the README asked for.
4. **The drift_check harness moves the bottleneck from the GPU to the environment.** It makes
   under one LLM call per episode (677 prompt tokens, about 1,000x fewer than the zero-shot
   agents) and the LLM is 1% of its wall time. 91% of its time (146 s of 161) is AssetOpsBench
   `history` calls through MCP (7,484 calls, 1.5 s median each). The next speed-up is there,
   not in serving: read the sensors once per check instead of once per day of window, or
   batch the reads.
5. **Server load was light.** vLLM's queue time was 0% in every profiled batch: 4 parallel
   episodes do not saturate the GPU, which is the case for Rohan's concurrency sweep below.

## Latency per stage (selected; ms)

| agent | stage | calls | mean | median p50 | max p95 |
|---|---|---|---|---|---|
| tool_loop | llm.chat | 1,530 | 2,464 | 2,691 | 5,075 |
| tool_loop | env.step | 1,536 | 428 | 297 | 3,594 |
| memory_w8 | llm.chat | 1,681 | 1,776 | 1,777 | 9,093 |
| memory_w8 | llm.notes | 304 | 7,430 | 5,674 | 20,582 |
| plan_execute | llm.chat | 6,193 | 2,504 | 1,157 | 9,568 |
| plan_execute | env.step | 4,348 | 121 | 44 | 874 |
| drift_check + LLM | mcp.aob (history) | 7,484 | 1,957 | 1,525 | 9,664 |
| drift_check + LLM | sim.advance | 6,000 | 5 | 4 | 14 |

## Serving study (Rohan)

`infra/sweep.sh` and `infra/study/`: the tool loop with Qwen3-8B on one A100 40 GB, vLLM 0.32.0,
40,960-token context, run on Dec 11. Default flags vs an fp8 KV cache vs prefix caching off, at
1-16 parallel episodes. Each row is the mean of 3 batches (± their standard deviation) of 20
episodes, or 10 at one stream, on the ten base scenarios at development seeds (from 1000). The
30 runs are in W&B (`hpml-projects/assetopsgym`, tags `default`, `fp8`, `nocache`).

| configuration | streams | rollouts / GPU-h | vs baseline | tokens generated / s | GPU util % | prefix-cache hit % | score |
|---|---|---|---|---|---|---|---|
| **default (baseline)** | 1 | 45.8 ± 4.3 | 1.0x | 50 | 86 | 98 | -0.13 |
| default | 4 | 119.2 ± 7.1 | 2.6x | 134 | 98 | 98 | -0.09 |
| default | 8 | 127.1 ± 22.0 | 2.8x | 146 | 99 | 95 | -0.07 |
| default | 12 | 130.8 ± 28.7 | 2.9x | 143 | 99 | 94 | -0.06 |
| default | 16 | 55.0 ± 11.0 | 1.2x | 64 | 99 | 71 | -0.07 |
| fp8 KV cache | 8 | 251.7 ± 2.4 | 5.5x | 228 | 97 | 98 | -0.17 |
| **fp8 KV cache** | 12 | 270.1 ± 24.3 | 5.9x | 253 | 98 | 98 | -0.12 |
| fp8 KV cache | 16 | 210.5 ± 61.8 | 4.6x | 219 | 98 | 96 | -0.17 |
| prefix caching off | 1 | 16.1 ± 0.0 | 0.35x | 21 | 94 | 0 | -0.16 |
| prefix caching off | 4 | 22.6 ± 1.1 | 0.49x | 24 | 100 | 0 | -0.06 |

Mean seconds per request, from vLLM's own metrics:

| configuration | streams | queue | prefill | decode | time to first token | end to end |
|---|---|---|---|---|---|---|
| default (baseline) | 1 | 0.00 | 0.09 | 1.29 | 0.14 | 1.43 |
| default | 4 | 0.00 | 0.13 | 1.79 | 0.21 | 2.00 |
| default | 8 | 0.32 | 0.30 | 2.80 | 0.74 | 3.53 |
| default | 12 | 0.80 | 0.41 | 3.71 | 1.36 | 5.07 |
| default | 16 | 8.53 | 1.29 | 7.46 | 9.99 | 17.45 |
| fp8 KV cache | 8 | 0.00 | 0.14 | 1.66 | 0.23 | 1.89 |
| fp8 KV cache | 12 | 0.00 | 0.15 | 2.14 | 0.25 | 2.39 |
| fp8 KV cache | 16 | 0.11 | 0.22 | 3.12 | 0.44 | 3.56 |
| prefix caching off | 1 | 0.00 | 2.56 | 1.38 | 2.62 | 4.00 |
| prefix caching off | 4 | 1.50 | 3.02 | 6.81 | 4.63 | 11.45 |

- **Batching gives 2.6x at 4 streams and little more up to 12**, then falls to 1.2x at 16. The
  likely cause is KV-cache capacity (139,552 tokens): at 16 streams the prefix-cache hit rate
  drops to 71% and a request waits 8.5 s in the queue.
- **An fp8 KV cache (287,040 tokens) removes the queueing** and reaches 5.9x at 12 streams. Part
  of that is shorter episodes (47 requests each against 54 for default at 12); by tokens
  generated per second the gain over the baseline is 5.0x.
- **Prefix caching matters even without batching:** with it off, prefill goes from 0.09 to
  2.56 s a request and the baseline drops to 16.1 rollouts per GPU-hour.

Read these with three cautions.

- **A rollout here is a truncated episode.** None of the 540 episodes was driven to day 60; the
  median agent reached day 8 (the 10th to 90th percentile is 6-16). 333 stopped on a full
  context, 127 on the turn limit and 72 because the model stopped calling tools; in 8 the model
  ended the shift itself. The gym then runs the rest of the shift without the agent and scores it.
- **fp8 changes what the model does.** At 8-16 streams 53 of 180 fp8 episodes stopped because the
  model made no tool calls, against 11 of 180 on default flags, and the score is lower (-0.15
  against -0.07). Single batches at one stream also range from -0.06 to -0.16.
- **The spread at 8-16 streams is wide** (162-280 rollouts per GPU-hour for fp8 at 16).

## Limitations

- No GPU utilisation log for these batches (`--gpu-log` was not collected), and the RunPod
  batches have no vLLM /metrics scrape, so their queue/prefill/decode split is blank.
- Two GPUs: absolute throughput is not comparable across the A100 and 4090 rows.
- Plan-Execute: 28 of 30 episodes (2 failed on their first request with a RunPod proxy 405).

## Reproduce

```bash
uv run python -m assetopsgym.profile_report runs/t9_exp1 runs/t9_exp2 runs/t9_final
```

## Full profile_report.py output

## Time per episode (mean, seconds)

| agent | episodes | wall s | LLM s | env s | sim s | CouchDB s | AOB MCP s | LLM % of wall |
|---|---|---|---|---|---|---|---|---|
| drift_check_z3_24h_llm | 100 | 160.8 | 1.4 | 156.0 | 2.4 | 6.1 | 146.5 | 1 |
| drift_check_z3_24h_rule | 100 | 80.4 | 0.0 | 79.7 | 0.2 | 2.7 | 74.9 | 0 |
| drift_check_z3_24h_rule_alarms | 100 | 91.4 | 0.0 | 90.6 | 0.3 | 3.1 | 85.0 | 0 |
| memory_w8 | 30 | 185.9 | 174.8 | 10.2 | 0.3 | 1.5 | 8.0 | 94 |
| plan_execute | 28 | 577.5 | 553.9 | 19.5 | 3.6 | 3.0 | 13.2 | 96 |
| rule_check_24h | 100 | 20.9 | 1.1 | 12.5 | 0.3 | 5.5 | 4.6 | 5 |
| search_k4_adaptive_judge_t0.7 | 29 | 171.1 | 121.5 | 21.3 | 27.6 | 2.1 | 17.5 | 71 |
| search_k4_decisions_judge_t0.7 | 30 | 170.7 | 164.2 | 15.7 | 0.2 | 0.9 | 14.4 | 96 |
| tool_loop | 30 | 157.7 | 125.7 | 22.6 | 8.3 | 1.6 | 19.6 | 80 |

## Work per episode (mean)

| agent | turns | LLM calls | prompt tok | completion tok | prompt tok / call | tok / sim h | days driven | sim h / wall s |
|---|---|---|---|---|---|---|---|---|
| drift_check_z3_24h_llm | 184.8 | 0.8 | 677 | 50 | 806 | 1 | 60.0 | 9.57 |
| drift_check_z3_24h_rule | 183.9 | 0.0 | 0 | 0 |  | 0 | 60.0 | 18.23 |
| drift_check_z3_24h_rule_alarms | 184.0 | 0.0 | 0 | 0 |  | 0 | 60.0 | 15.78 |
| memory_w8 | 56.6 | 66.2 | 450,047 | 6,600 | 6,802 | 3,346 | 10.0 | 1.41 |
| plan_execute | 155.3 | 221.2 | 392,271 | 19,552 | 1,774 | 339 | 53.0 | 2.99 |
| rule_check_24h | 112.5 | 1.0 | 831 | 38 | 831 | 1 | 60.0 | 101.93 |
| search_k4_adaptive_judge_t0.7 | 51.2 | 54.9 | 897,773 | 3,826 | 16,364 | 4,753 | 17.4 | 3.43 |
| search_k4_decisions_judge_t0.7 | 50.9 | 60.8 | 1,019,114 | 4,601 | 16,762 | 9,837 | 9.9 | 2.25 |
| tool_loop | 51.2 | 51.0 | 837,389 | 4,037 | 16,419 | 5,368 | 14.7 | 3.33 |

## Latency per stage

| agent | stage | calls | mean ms | p50 ms (median) | p95 ms (max) | total s |
|---|---|---|---|---|---|---|
| drift_check_z3_24h_llm | client.reset | 100 | 3,349 | 987 | 33,651 | 335 |
| drift_check_z3_24h_llm | client.step | 18479 | 844 | 94 | 7,722 | 15,603 |
| drift_check_z3_24h_llm | env.step | 18479 | 838 | 89 | 7,710 | 15,490 |
| drift_check_z3_24h_llm | mcp.aob | 7484 | 1,957 | 1,525 | 9,664 | 14,648 |
| drift_check_z3_24h_llm | couch.write_rows | 6100 | 87 | 49 | 756 | 530 |
| drift_check_z3_24h_llm | sim.advance | 6000 | 5 | 4 | 14 | 28 |
| drift_check_z3_24h_rule | client.reset | 100 | 637 | 572 | 1,313 | 64 |
| drift_check_z3_24h_rule | client.step | 18394 | 433 | 53 | 2,480 | 7,972 |
| drift_check_z3_24h_rule | env.step | 18394 | 430 | 49 | 2,475 | 7,907 |
| drift_check_z3_24h_rule | mcp.aob | 7400 | 1,012 | 886 | 3,530 | 7,487 |
| drift_check_z3_24h_rule | couch.write_rows | 6100 | 40 | 29 | 206 | 242 |
| drift_check_z3_24h_rule | sim.advance | 6000 | 3 | 3 | 7 | 19 |
| drift_check_z3_24h_rule_alarms | client.reset | 100 | 732 | 701 | 1,509 | 73 |
| drift_check_z3_24h_rule_alarms | client.step | 18403 | 492 | 65 | 2,124 | 9,059 |
| drift_check_z3_24h_rule_alarms | env.step | 18403 | 488 | 61 | 2,117 | 8,977 |
| drift_check_z3_24h_rule_alarms | mcp.aob | 7400 | 1,149 | 1,089 | 2,268 | 8,499 |
| drift_check_z3_24h_rule_alarms | couch.write_rows | 6100 | 44 | 35 | 118 | 267 |
| drift_check_z3_24h_rule_alarms | sim.advance | 6000 | 4 | 4 | 5 | 23 |
| memory_w8 | llm.chat | 1681 | 1,776 | 1,777 | 9,093 | 2,985 |
| memory_w8 | llm.notes | 304 | 7,430 | 5,674 | 20,582 | 2,259 |
| memory_w8 | client.reset | 30 | 921 | 491 | 5,582 | 28 |
| memory_w8 | client.step | 1697 | 180 | 55 | 1,356 | 306 |
| memory_w8 | env.step | 1697 | 172 | 51 | 1,342 | 291 |
| memory_w8 | mcp.aob | 944 | 253 | 198 | 3,254 | 239 |
| memory_w8 | couch.write_rows | 230 | 119 | 51 | 1,734 | 27 |
| memory_w8 | sim.advance | 200 | 9 | 4 | 159 | 2 |
| plan_execute | llm.chat | 6193 | 2,504 | 1,157 | 9,568 | 15,509 |
| plan_execute | client.reset | 28 | 3,868 | 450 | 24,612 | 108 |
| plan_execute | client.step | 4348 | 126 | 47 | 879 | 547 |
| plan_execute | env.step | 4348 | 121 | 44 | 874 | 525 |
| plan_execute | mcp.aob | 1438 | 256 | 71 | 1,558 | 369 |
| plan_execute | couch.write_rows | 967 | 64 | 34 | 471 | 62 |
| plan_execute | sim.advance | 939 | 8 | 4 | 92 | 8 |
| rule_check_24h | client.reset | 100 | 7,256 | 1,044 | 218,707 | 726 |
| rule_check_24h | client.step | 11254 | 111 | 67 | 454 | 1,247 |
| rule_check_24h | env.step | 11254 | 105 | 61 | 445 | 1,180 |
| rule_check_24h | mcp.aob | 200 | 2,280 | 2,015 | 10,340 | 456 |
| rule_check_24h | couch.write_rows | 6100 | 78 | 48 | 525 | 477 |
| rule_check_24h | sim.advance | 6000 | 4 | 4 | 15 | 25 |
| search_k4_adaptive_judge_t0.7 | llm.sample | 1585 | 2,222 | 2,619 | 19,503 | 3,522 |
| search_k4_adaptive_judge_t0.7 | llm.judge | 6 | 282 | 265 | 422 | 2 |
| search_k4_adaptive_judge_t0.7 | client.reset | 29 | 28,731 | 1,346 | 183,194 | 833 |
| search_k4_adaptive_judge_t0.7 | client.step | 1484 | 417 | 293 | 3,532 | 619 |
| search_k4_adaptive_judge_t0.7 | env.step | 1484 | 402 | 292 | 3,498 | 597 |
| search_k4_adaptive_judge_t0.7 | mcp.aob | 870 | 582 | 331 | 3,370 | 507 |
| search_k4_adaptive_judge_t0.7 | couch.write_rows | 121 | 308 | 119 | 3,223 | 37 |
| search_k4_adaptive_judge_t0.7 | sim.advance | 92 | 36 | 24 | 743 | 3 |
| search_k4_decisions_judge_t0.7 | llm.sample | 1811 | 2,718 | 2,301 | 11,557 | 4,922 |
| search_k4_decisions_judge_t0.7 | llm.judge | 13 | 233 | 198 | 337 | 3 |
| search_k4_decisions_judge_t0.7 | client.reset | 30 | 573 | 413 | 3,395 | 17 |
| search_k4_decisions_judge_t0.7 | client.step | 1528 | 308 | 259 | 2,478 | 471 |
| search_k4_decisions_judge_t0.7 | env.step | 1528 | 302 | 255 | 2,436 | 462 |
| search_k4_decisions_judge_t0.7 | mcp.aob | 1090 | 396 | 271 | 3,167 | 432 |
| search_k4_decisions_judge_t0.7 | couch.write_rows | 116 | 166 | 121 | 1,637 | 19 |
| search_k4_decisions_judge_t0.7 | sim.advance | 86 | 14 | 6 | 90 | 1 |
| tool_loop | llm.chat | 1530 | 2,464 | 2,691 | 5,075 | 3,770 |
| tool_loop | client.reset | 30 | 9,320 | 959 | 61,198 | 280 |
| tool_loop | client.step | 1536 | 441 | 301 | 3,624 | 678 |
| tool_loop | env.step | 1536 | 428 | 297 | 3,594 | 658 |
| tool_loop | mcp.aob | 1032 | 570 | 300 | 4,694 | 588 |
| tool_loop | couch.write_rows | 104 | 246 | 153 | 1,824 | 26 |
| tool_loop | sim.advance | 74 | 25 | 23 | 108 | 2 |

## Batches

| batch | episodes | errors | wall min | rollouts / h | vLLM queue % | prefill % | decode % | prefix-cache hit % | decode tok/s | GPU util % | GPU mem peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| memory_w8 | 30 | 0 | 24.3 | 74.07 | 0 | 5 | 95 | 96 | 42 |  |  |
| plan_execute | 28 | 2 | 69.6 | 24.14 |  |  |  |  |  |  |  |
| tool_loop | 30 | 0 | 22.3 | 80.63 | 0 | 5 | 95 | 98 | 37 |  |  |
| search_k4_adaptive_judge_t0.7 | 29 | 1 | 23.0 | 75.62 | 0 | 5 | 95 | 98 | 36 |  |  |
| search_k4_decisions_judge_t0.7 | 30 | 0 | 23.3 | 77.11 | 0 | 5 | 95 | 97 | 41 |  |  |
| drift_check_z3_24h_llm | 100 | 0 | 67.2 | 89.33 |  |  |  |  |  |  |  |
| drift_check_z3_24h_rule | 100 | 0 | 33.7 | 178.07 |  |  |  |  |  |  |  |
| drift_check_z3_24h_rule_alarms | 100 | 0 | 38.2 | 157.17 |  |  |  |  |  |  |  |
| rule_check_24h | 64 | 36 | 33.4 | 114.97 |  |  |  |  |  |  |  |
