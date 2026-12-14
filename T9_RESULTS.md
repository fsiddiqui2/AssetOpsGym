# T9 results: agents on AssetOpsGym (held-out test seeds)

Model: Qwen/Qwen3-8B (vLLM; GCP A100 for the zero-shot agents, RunPod RTX 4090 for
drift_check+LLM, rule_check and Plan-Execute). 10 base scenarios, 60-day shift. Score: 0 = the plant's
threshold rule, 1 = oracle (knows the fault and its onset). Mean ± 95% t-interval over seeds.

## Headline

| agent | test episodes | score | faults prevented | prompt tokens / ep |
|---|---|---|---|---|
| do nothing (reference) | — | -0.06 | — | — |
| AssetOpsBench Plan-Execute | 28 | -0.36 ± 0.25 | 6/28 | ~392k |
| tool_loop (zero-shot) | 30 | -0.06 ± 0.29 | 3/30 | ~837k |
| memory, window 8 | 30 | -0.07 ± 0.29 | 3/30 | ~450k |
| search, adaptive K=4 | 29 | -0.10 ± 0.29 | 2/29 | ~898k |
| search, fixed K=4 | 30 | -0.07 ± 0.29 | 3/30 | ~1,019k |
| threshold rule (reference, the zero) | — | 0.25 | — | — |
| rule_check (alarm-triggered, LLM FILE/WAIT) | 100 | 0.24 ± 0.10 | 30/100 | ~830 |
| drift_check + alarms (ablation, no LLM) | 100 | 0.78 ± 0.09 | 74/100 | 0 |
| **drift_check, rule only** | 100 | **0.88 ± 0.07** | 74/100 | 0 |
| **drift_check + LLM check** | 100 | **0.89 ± 0.07** | 74/100 | ~680 |
| oracle (reference) | — | 1.00 | — | — |

## Findings

1. **Zero-shot LLM agents score at "do nothing" level.** In the tool_loop/memory/search
   transcripts, 59% of tool calls were sensor_stats and 18% acknowledge_alert; none filed a
   work order. Episodes ended on the turn limit or a full context, often before driving the
   clock far.
2. **Moving the clock and the bookkeeping into the harness fixes that, but the trigger decides
   the score.** rule_check (wake on operator alarms, LLM decides FILE/WAIT) only matches the
   threshold rule (0.24 vs 0.25): in rl_fast and rl_masked_by_blips the first alarm comes the
   day the chiller trips, too late for any alarm-driven agent.
3. **drift_check wakes on sensor drift instead** (daily median of each fault's sensor vs the
   14-day pre-shift baseline, z >= 3, running ticks only), which on the dev seeds came 4-10
   days before the alarm, and projects days-to-trip to choose URGENT vs PLANNED. It scores
   0.88 with no LLM and 0.89 with the LLM check, about 1,000x fewer tokens than the zero-shot
   agents. The LLM's gain over the rule is inside the confidence interval.
4. **Ablation: also following alarms lowers the score to 0.78**, entirely on
   healthy_chatter (1.00 -> 0.00): the chattering sensor's alarms cause a needless visit.
5. **AssetOpsBench's Plan-Execute scores worst (-0.36).** Unlike the other zero-shot agents it
   drives most of the shift (53 of 60 days) and prevents more failures (6/28), but it acts on
   healthy or masked chillers (healthy_chatter -0.92, rl_no_skill -1.00), so needless visits
   cost more than it saves. It also uses the most LLM time (554 s/episode). Some planned steps
   name no tool server ("Unknown server ''") and are skipped.
6. Remaining losses: cw_parts_wait (48 h parts lead time: detected but still late) and
   cf_incipient_defer (urgency misjudged on some seeds).

## Notes and limitations

- Thresholds (z = 3, trip-z per fault) were tuned on dev seeds 1000-1009 with a scripted
  version on the pure simulator; test seeds 2000-2009 were run once per agent.
- Zero-shot agents: 3 test seeds; harness agents: 10 test seeds.
- On Dec 12 the gym's sensor database (AssetOpsBench IoT server, "unauthorized") failed
  mid-run; those episodes were discarded and rerun. drift_check now fails an episode loudly
  if its sensor feed errors (patch 0009) instead of reading it as "no drift".
- Plan-Execute ran on 3 test seeds (2000-2002); 28/30 episodes, the other 2 (cf_fast and
  cf_noshow, seed 2000) failed on their first request with a RunPod proxy 405 and are excluded.
  It must run inside AssetOpsBench's environment, with `mcp` pinned to AssetOpsBench's version
  (otherwise `agents.mcp` fails to import `MCPServerStdio`):
  `uv run --no-sync --project ../AssetOpsBench --with-editable '.[profile]' --with "mcp==1.26.0" python -P -m assetopsgym.rollouts --agent plan_execute ...`
- RunPod vLLM ran with max-model-len 24576 (the A100 runs used 32768); drift_check and
  rule_check prompts are far below either.

## Full tables (eval_table.py output)

### Harness agents (runs/t9_final)
## Score by scenario (mean ± 95% CI over seeds)

| agent | cf_fast | cf_incipient_defer | cf_noshow | cf_remote_crew | cw_parts_wait | healthy_chatter | healthy_quiet | rl_fast | rl_masked_by_blips | rl_no_skill | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| drift_check_z3_24h_llm | 1.00 ± 0.00 | 0.57 ± 0.49 | 1.00 ± 0.00 | 0.96 ± 0.09 | 0.38 ± 0.38 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.89 ± 0.07 |
| drift_check_z3_24h_rule | 1.00 ± 0.00 | 0.43 ± 0.53 | 1.00 ± 0.00 | 0.96 ± 0.09 | 0.38 ± 0.38 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.88 ± 0.07 |
| drift_check_z3_24h_rule_alarms | 1.00 ± 0.00 | 0.43 ± 0.53 | 1.00 ± 0.00 | 0.96 ± 0.09 | 0.38 ± 0.38 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.78 ± 0.09 |
| rule_check_24h | 0.05 ± 0.17 | -0.29 ± 0.32 | 0.81 ± 0.43 | 1.00 ± 0.00 | -0.07 ± 0.11 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.02 ± 0.02 | -0.04 ± 0.02 | -0.04 ± 0.02 | 0.24 ± 0.10 |
| ref:do_nothing | -0.13 ± 0.00 | 1.00 ± 0.00 | -0.89 ± 0.00 | -1.00 ± 0.00 | -0.49 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.04 ± 0.00 | -0.06 ± 0.00 | -1.00 ± 0.00 | -0.06 ± 0.15 |
| ref:oracle | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| ref:threshold | 0.05 ± 0.17 | -0.29 ± 0.32 | 0.81 ± 0.43 | 1.00 ± 0.00 | -0.03 ± 0.03 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.01 | -0.02 ± 0.02 | -0.04 ± 0.02 | 0.25 ± 0.10 |

## How the agents ran

| agent | episodes | days driven | stopped by | failures prevented | prompt tokens / ep | LLM s / ep |
|---|---|---|---|---|---|---|
| drift_check_z3_24h_llm | 100 | 60.0 | itself 100 | 74/100 | 677 | 1 |
| drift_check_z3_24h_rule | 100 | 60.0 | itself 100 | 74/100 | 0 | 0 |
| drift_check_z3_24h_rule_alarms | 100 | 60.0 | itself 100 | 74/100 | 0 | 0 |
| rule_check_24h | 100 | 60.0 | itself 100 | 30/100 | 831 | 1 |

### Zero-shot tool loop, memory and Plan-Execute (runs/t9_exp1)
## Score by scenario (mean ± 95% CI over seeds)

| agent | cf_fast | cf_incipient_defer | cf_noshow | cf_remote_crew | cw_parts_wait | healthy_chatter | healthy_quiet | rl_fast | rl_masked_by_blips | rl_no_skill | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| memory_w8 | -0.13 ± 0.00 | 0.98 ± 0.06 | -0.90 ± 0.03 | -1.00 ± 0.00 | -0.49 ± 0.00 | 0.99 ± 0.06 | 1.00 ± 0.00 | -0.04 ± 0.00 | -0.06 ± 0.01 | -1.00 ± 0.00 | -0.07 ± 0.29 |
| plan_execute | 0.26 ± 6.72 | -0.64 ± 1.57 | -0.05 ± 12.07 | -0.39 ± 2.64 | -0.56 ± 0.04 | -0.92 ± 0.34 | 0.49 ± 0.90 | -0.15 ± 0.08 | -0.38 ± 0.32 | -1.00 ± 0.00 | -0.36 ± 0.25 |
| tool_loop | -0.13 ± 0.00 | 1.00 ± 0.00 | -0.89 ± 0.00 | -1.00 ± 0.00 | -0.49 ± 0.00 | 0.97 ± 0.07 | 1.00 ± 0.02 | -0.04 ± 0.01 | -0.06 ± 0.01 | -1.00 ± 0.00 | -0.06 ± 0.29 |
| ref:do_nothing | -0.13 ± 0.00 | 1.00 ± 0.00 | -0.89 ± 0.00 | -1.00 ± 0.00 | -0.49 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.04 ± 0.00 | -0.06 ± 0.00 | -1.00 ± 0.00 | -0.06 ± 0.29 |
| ref:oracle | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| ref:threshold | 0.00 ± 0.00 | -0.43 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.02 ± 0.07 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.06 | -0.02 ± 0.08 | -0.04 ± 0.09 | 0.25 ± 0.19 |

## How the agents ran

| agent | episodes | days driven | stopped by | failures prevented | prompt tokens / ep | LLM s / ep |
|---|---|---|---|---|---|---|
| memory_w8 | 30 | 9.9 | no tool calls 3, turn limit 26, itself 1 | 3/30 | 450,047 | 175 |
| plan_execute | 28 | 53.0 | round limit 11, itself 17 | 6/28 | 392,271 | 554 |
| tool_loop | 30 | 14.7 | turn limit 17, context full 8, no tool calls 5 | 3/30 | 837,389 | 126 |

### Parallel search (runs/t9_exp2)
## Score by scenario (mean ± 95% CI over seeds)

| agent | cf_fast | cf_incipient_defer | cf_noshow | cf_remote_crew | cw_parts_wait | healthy_chatter | healthy_quiet | rl_fast | rl_masked_by_blips | rl_no_skill | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| search_k4_adaptive_judge_t0.7 | -0.13 ± 0.01 | 0.96 ± 0.49 | -0.90 ± 0.01 | -1.00 ± 0.00 | -0.49 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.04 ± 0.00 | -0.06 ± 0.01 | -1.00 ± 0.00 | -0.10 ± 0.29 |
| search_k4_decisions_judge_t0.7 | -0.13 ± 0.00 | 0.97 ± 0.11 | -0.89 ± 0.00 | -1.00 ± 0.00 | -0.49 ± 0.00 | 0.92 ± 0.36 | 1.00 ± 0.00 | -0.06 ± 0.07 | -0.06 ± 0.00 | -1.00 ± 0.00 | -0.07 ± 0.29 |
| ref:do_nothing | -0.13 ± 0.00 | 1.00 ± 0.00 | -0.89 ± 0.00 | -1.00 ± 0.00 | -0.49 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.04 ± 0.00 | -0.06 ± 0.00 | -1.00 ± 0.00 | -0.06 ± 0.29 |
| ref:oracle | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| ref:threshold | 0.00 ± 0.00 | -0.43 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.02 ± 0.07 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.06 | -0.02 ± 0.08 | -0.04 ± 0.09 | 0.25 ± 0.19 |

## How the agents ran

| agent | episodes | days driven | stopped by | failures prevented | prompt tokens / ep | LLM s / ep |
|---|---|---|---|---|---|---|
| search_k4_adaptive_judge_t0.7 | 29 | 17.4 | turn limit 16, context full 11, no tool calls 2 | 2/29 | 897,773 | 122 |
| search_k4_decisions_judge_t0.7 | 30 | 9.9 | turn limit 14, no tool calls 6, context full 10 | 3/30 | 1,019,114 | 164 |
