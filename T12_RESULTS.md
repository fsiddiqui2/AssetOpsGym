# T12 results: can LoRA teach the tool loop what the drift_check harness does?

T9 found that Qwen3-8B as a zero-shot tool loop scores at the do-nothing level (-0.06), while
drift_check, which reads the sensors and moves the clock in code, scores 0.88. T12 asks whether
supervised fine-tuning on expert transcripts can teach the plain tool loop that skill, with no
harness at test time.

**Short answer: not yet.** The teacher is strong (0.87 on the test seeds), but both LoRA
students failed at test time, with train/serve chat-template mismatches that we diagnosed. We
then retrained v1 and served it with the fix (`t12/keep_think.py`): the prompts now match the
training text, and the student **still scores at the do-nothing level (-0.11)**. The template
mismatch was real but was not the only cause (see "v1 retrained" below).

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
- **Template:** all 3,280 assistant turns of the training data render identically with the fixed
  template (3,116 differ with the stock one), and vLLM's own tokens matched on the 3 turns checked.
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

Not tried: more weight or epochs on turn 1; training on histories with mistakes in them (DAgger
style); forcing a tool call at serving time.

One difference from training remains: the description of `asset_detail` lacks one sentence (an older
AssetOpsBench checkout). Turn 1 goes wrong in the same way with the training tools.

## Findings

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
- Student evaluations use 3 test seeds (30 episodes); the teacher uses 10 (100 episodes).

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
```
