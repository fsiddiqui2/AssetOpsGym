# T12 results: can LoRA teach the tool loop what the drift_check harness does?

T9 found that Qwen3-8B as a zero-shot tool loop scores at the do-nothing level (-0.06), while
drift_check, which reads the sensors and moves the clock in code, scores 0.88. T12 asks whether
supervised fine-tuning on expert transcripts can teach the plain tool loop that skill, with no
harness at test time.

**Short answer: yes, after one round of corrections.** LoRA students trained only on the expert's
own perfect episodes failed at test time (-0.11 to -0.13, the do-nothing level). One DAgger-style
round, in which the expert answers conversations that already contain a mistake, took the same adapter
to **0.79 on the same 30 test episodes** (0.77 over 50; the expert gets 0.85 on those 50, the
threshold rule 0.25). It finishes every shift with no false dispatches. On 20 fault timings that are
nowhere in the training data it scores **0.88**, against the expert's 0.89. The limit of the claim:
the kinds of fault and of complication are the ones it was trained on.

## Pipeline

| step | file | what |
|---|---|---|
| teacher | `expert_agent.py` | drift_check's decisions played through the tool loop's own interface (`agent.drive()`), so every tool result and budget line is what the tool loop sees. Visible turns: `sensor_stats` on the three fault sensors, a one-line written reason, `create_work_order`, `advance_time(72)`. Decisions use running-tick medians from hidden `history` calls (privileged teacher). Alert rules silenced weekly to keep a 60-day transcript inside a 40k window. |
| data | `t12/build_sft.py` | latest episode per (variant, seed), score >= 0.5, as OpenAI-format messages + tool schemas |
| train | `t12/train_lora.py` (now the v2 rendering; `keep_think.py` rebuilds v1's text) | LoRA r=16 on all attention and MLP projections of Qwen3-8B, loss on assistant turns only (chunked, so the logits of a 38k-token sequence never exist at once), batch 1, grad-accum 8, 2 epochs, lr 1e-4 cosine |
| serve fix | `t12/keep_think.py` | a Qwen3 chat template that serves v1 exactly as it was trained, with a turn-by-turn proof |

Teacher data: dev seeds 1000-1004 x all 38 suite variants = 190 episodes, mean **0.86**, 0 false
dispatches; 164 kept (score >= 0.5). Median 38,331 tokens per episode (max 38,467), 1.76M
trained tokens (28% of all tokens). Training: one A100 SXM 80 GB, 41 steps, 119 min, 41.9 GB peak.

## Results (test seeds, the 10 base scenarios)

| agent | episodes | score | failures prevented | false dispatches | how episodes ended | prompt tokens / ep |
|---|---|---|---|---|---|---|
| teacher (expert, 72 h checks) | 100 | **0.87** | 70/100 | 0 | horizon | 0 (no LLM) |
| drift_check rule, 24 h checks (T9) | 100 | 0.88 | 74/100 | 0 | horizon | 0 |
| base Qwen3-8B tool loop, 40k window | 30 | -0.10 | 3/30 | 3 | no tool calls 13, turn limit 10, context full 7 | 824k |
| **LoRA v1** | 30 | **-0.13** | 3/30 | 4 | no tool calls 30 | 59k |
| **LoRA v1 retrained + template fix** | 30 | **-0.11** | 3/30 | 4 | no tool calls 27, context full 3 | 86k |
| **LoRA v1 + corrections** | 30 | **0.79** | 21/30 | 0 | horizon 30 | 444k |
| **LoRA v1 + corrections**, with 20 fresh episodes | 50 | **0.77** | 35/50 | 0 | horizon 50 | 445k |
| **LoRA v1 + corrections**, 20 unseen fault timings (expert: 0.89) | 20 | **0.88** | 20/20 | 0 | horizon 20 | - |
| LoRA v2 | 1 of 30 | (-1.0) | - | - | context full; 29 lost to proxy errors | - |

Per scenario, the LoRA v1 student matches the base model almost exactly (both at the do-nothing
pattern); the teacher's only weak scenario is cw_parts_wait (-0.20: a 48 h parts wait after a
72 h check cadence).

## What went wrong

1. **v1 (thinking off): history mismatch.** Training opened every assistant turn with an empty
   `<think></think>` block, as Qwen3 does when generating with thinking off. But Qwen3's chat
   template drops that block from *earlier* assistant turns, so from the second turn on vLLM
   showed the model a history it was never trained on. The student reproduced the expert's
   first turn, then wrote the expert's sentences ("Day 3 of 60 ... I advance 72 h ...") without
   emitting the tool call, and all 30 episodes ended on three turns with no tool call. On two of
   its own *training* episodes it failed the same way (0.44), which rules out plain
   non-generalization: training loss had reached 0.009.
2. **v2 (thinking on, re-rendered): opening-turn failure.** `train_lora.py` was changed to render
   with thinking on and no think blocks, and a check proved every inference prompt equal to the
   training text (100/100 turns). Later turns were then right (the probe at day 12 reproduced the
   expert verbatim with its tool calls), but the final loss stayed higher (0.034) and the first
   turn was never learned: with thinking on, Qwen3's prior to open with `<think>` competes with
   the target on every turn. In evaluation it wrote its own plan and called
   `sensor_coverage` + all-sensor `sensor_stats` repeatedly until the context filled.
3. **The fix.** `t12/keep_think.py` patches one condition in Qwen3's template so every
   assistant turn keeps its empty think block, then proves turn by turn that each prompt vLLM
   builds with it (thinking off) equals v1's training text. Serving v1 with it removes the v1
   mismatch. Evaluated on a retrained v1, next section.

## v1 retrained and served with the fix (Dec 17)

Same recipe and data, on Modal (`t12/modal_train.py`, profile in `t12/PROFILE.md`). The run was cut
off at step 38 of 41 and finished from its step-30 adapter with a fresh optimizer state; losses on
the repeated steps agree to within 0.001. Served by `t12/modal_serve.py` (vLLM 0.33.0), same 30 test
episodes (seeds 2000-2002), temperature 0. Score -0.11; do-nothing scores -0.06 on the same episodes.

What was ruled out:
- **Template, on the training data:** all 3,280 assistant turns render identically with the fixed
  template (3,116 differ with the stock one), and vLLM's own tokens matched on the 3 turns checked.
  **Correction:** this held only until the first stall. After the gym's "Keep going" message the
  first version of the fix still dropped the think block from earlier turns. The -0.11 was measured
  with that version. `keep_think.py` now covers both cases; with it the same adapter still stalls in
  20 of 20 dev episodes (-0.06), so the template was not what held it back.
- **Adapter loading:** the training loss measured through vLLM is 0.001-0.008 per turn on the first
  four turns of two episodes, in line with training.
- **Given the expert's history, it does call tools:** right after training it called them on all 6
  probed turns, including days 3 and 12.

What goes wrong is the student's own history:
- **Turn 1 is wrong in 30 of 30 episodes.** The expert opens every episode with the same 14 calls.
  The student skips the rule `high_kw_per_ton`, invents `power_while_on`, and makes 18-22 calls. At
  that point the right rule has only ~26% probability, so greedy decoding never picks it.
- **Turn 2 has no tool call in 24 of 30.** It mostly writes "Advancing 72 h." and stops without the
  call. 20 episodes ended after 3 simulated days. The longest got to day 54.
- A mean loss of 0.009 hides this: a few wrong tokens on turn 1 are enough, because every later turn
  was only ever trained after a perfect turn 1.

One difference from training remains: the description of `asset_detail` lacks one sentence (an older
AssetOpsBench checkout). Turn 1 goes wrong in the same way with the training tools.

## One round of corrections (Dec 17)

The student had only ever seen perfect histories, so one wrong turn left it somewhere it had no
training for. The fix is to show it those places, with the expert's answer:

- **Collect** (`correct_agent.py`): the student, or a scripted mistake, takes some of the turns; the
  expert rebuilds the date, readings and open orders from the conversation and answers the rest. 124
  episodes on dev seeds 1000-1004; the 94 that scored at least 0.5 were kept.
- **Mix** (`t12/build_mix.py`): those 94 plus 60 clean expert episodes. The mistakes are in the
  context but are never trained on. The first turn and the
  turns that file a work order count 3 times.
- **Train**: from the failed adapter, an update every 2 episodes instead of 8, 154 updates, 123 min on
  one A100 80 GB, 44.8 GB peak. Loss over the last 44 episodes: 0.001.

| | old adapter | corrected | expert, same episodes |
|---|---|---|---|
| dev gate, 20 episodes (seeds 1005-1006) | -0.06 | 0.66 | - |
| test, seeds 2000-2002, 30 episodes | -0.11 | **0.79** | 0.88 |
| fresh test, seeds 2003-2004, 20 episodes | - | **0.73** | 0.80 |
| all 50 test episodes | - | **0.77** (95% 0.62-0.89) | 0.85 |
| turn 1 right | 0 of 30 | 50 of 50 | |
| episodes with a stall | 29 of 30 | 0 of 50 | |

The old adapter's dev and test rows use the full and the first template fix, respectively. The 95%
range resamples episodes. Each test set was run once, after the dev gate passed. The first 30 had
already been used to diagnose the old adapter; the 20 fresh ones had not. 30 fresh episodes were
planned and 20 run, to stay inside the GPU budget.

- **It reads the sensors.** 2,845 of the 2,850 readings it wrote in the 50 test episodes equal the
  tool result it had just received; the other 5 are off by less than 0.1.
- **It scores the same as the expert in 47 of 50 episodes.**
- **All 3 losses are one mistake.** In `cf_incipient_defer` it finds the fault on the expert's day,
  then guesses the time to failure ("about 18 days" where the expert computed 32) and files an
  urgent order where a planned one was right (-0.43). The expert does this sum in code; the student
  has to do it in its head. A tool that extrapolates the trend would be the direct fix.
- `cw_parts_wait` is lost by both (-0.20): the parts wait is too long for a check every 72 h.

### Fault timings it never saw

A test seed changes only the noise: each scenario's fault starts on the same day as in training. So we
took the suite's eight faulty scenarios and gave them 20 new onset days and fault speeds
(`t12/held_out.py`), committed the list (522b458), and ran the student on them once, seed 2010.

| 20 episodes | score | failures prevented | false dispatches |
|---|---|---|---|
| corrected student | **0.88** (95% 0.70-1.00) | 20/20 | 0 |
| expert | 0.89 | 18/20 | 1 |
| threshold rule | -0.04 | | |
| do nothing | -0.29 | | |

- **It has not memorized days.** It files on new days that fit the new onsets, and 1,137 of the 1,140
  readings it wrote equal the tool result.
- **Its trigger is looser than the expert's.** It filed 3 days before the expert in 6 episodes, in 4
  of them at -2.5 to -2.9 sd, under the expert's 3 sd rule. That saved two fast leaks the expert
  caught too late. It is not better judgement: the same looseness could cost false dispatches
  elsewhere, though there were none here or in the 10 healthy test episodes.
- **It does not work out the time to failure.** It wrote "13 days" or "18 days" in 14 of 20 orders,
  whatever the trend. That cost it 2 of the 3 `cf_incipient_defer` episodes (0.0 and -0.33; the
  expert got 1.0), the same mistake as in the main test. When the shift was nearly over, the guess
  still led to the right order.

18 of the 20 were run twice: in the first attempt Modal's gateway refused requests for about 20 s,
which ended them without a result. The 2 that had finished were kept.

What was not isolated: corrections, 4 times as many updates and the extra turn weights
changed together, so the gain is not attributed to any one of them.

Files: `t12/train_run/*_corrections.*` (step log, metrics, per-episode scores). W&B
`hpml-projects/assetopsgym`: training `boravf6w` (with the training set as an artifact), test
`9ry6thr5`, `g82gj5re`, `9bo42qde`, unseen timings `nlbhmm3l` and `xrznpw2a`. Adapter:
https://huggingface.co/fsiddiqui2/qwen3-8b-assetopsgym-t12-lora-corrected

## Findings

- **Imitating perfect episodes was not enough.** The training loss was already 0.009 when the student
  scored at the do-nothing level, so the loss did not show the failure; playing episodes did. A round
  with corrected mistakes and more updates fixed it.

- **Imitation fine-tuning of a tool-calling agent is very sensitive to the exact chat template
  at serving time**, and for Qwen3 the thinking/non-thinking switch changes how *past* turns are
  rendered, not only the turn being generated. A loss of 0.009 said nothing about test-time
  behaviour; a prefix-equality check between training text and inference prompts
  (`check_prefixes` in `train_lora.py`, `keep_think.py`) is cheap and should come before any
  GPU hours.
- Even failing, the student used 14x fewer prompt tokens than the base model (59k vs 824k per
  episode) because it stopped early; that is not a win.
- The teacher shows the target is learnable as text: a 72 h, tool-loop-format policy scores 0.87,
  within noise of drift_check's 0.88.
- `agent.py` fix found along the way: a tool call whose arguments are valid JSON but not an
  object (the student sent `"AL107"`) crashed the episode; the tool loop now passes `{}` and the
  gym returns its normal argument error.

## Limitations

- The first v1 and v2 adapters were not kept: the pod was lost to a connectivity failure before they
  were downloaded. The retrained v1 is at
  https://huggingface.co/fsiddiqui2/qwen3-8b-assetopsgym-t12-lora.
- v2 was evaluated on one episode only; the rest failed on RunPod proxy 405/504 errors caused by
  its runaway, very long requests.
- **Generalization is tested over seeds and fault timings only.** New kinds of fault, complications or
  equipment were not tested, and the timing test is one seed per timing.
- The corrected student is a single training run (one training seed).
- Student evaluations use 3 to 5 test seeds (30 to 50 episodes); the teacher uses 10 (100 episodes).

## Reproduce

```bash
# teacher data (no GPU; gym + CouchDB running)
AOG_PROFILE_DIR=runs/t12_expert_v2 uv run --extra agent python -m assetopsgym.expert_agent \
  --envs 6 --episodes 190 --seed0 1000 --variant <38 suite variants>
python t12/build_sft.py runs/t12_expert_v2 --min-score 0.5 -o sft.jsonl
# on an 80 GB GPU
python t12/train_lora.py --data sft.jsonl --out lora --check   # proves prompt == training text
python t12/train_lora.py --data sft.jsonl --out lora
# v1 + template fix, on Modal (SFT_DATA, VLLM_API_KEY: see each file)
modal run --detach t12/modal_train.py
ADAPTER=full/adapter modal deploy t12/modal_serve.py
# corrections: collect (see each file's docstring), mix, train
python -m assetopsgym.correct_agent --student expert ...
python t12/build_mix.py ...
SFT_DATA=mix.jsonl modal run --detach t12/modal_train.py \
  --name fix --init resumed/adapter --accum 2 --boost 3
ADAPTER=fix/adapter modal deploy t12/modal_serve.py
# unseen fault timings: this gym, then rollouts with its --list as --variant, --seed0 2010
python t12/held_out.py --port 8010
```
