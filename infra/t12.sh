#!/usr/bin/env bash
# T12 LoRA distillation, held-out test + shift eval, and 1-round RFT.
# Run from the repo root (CouchDB + gym on :8000; vLLM on :8001 for
# eval and rft-sample):
#   infra/t12.sh teacher      190 dev episodes (no GPU) -> sft.jsonl
#   infra/t12.sh eval         10 base scenarios x 10 test seeds (2000+)
#   infra/t12.sh shift        28 non-base variants x 3 test seeds
#   infra/t12.sh rft-sample   K=8 rollouts at T=0.7 on weak scenarios
#   infra/t12.sh rft-data     merge teacher + RFT winners -> rft.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-expert}  # vLLM --lora-modules name, or Qwen/Qwen3-8B
ENVS=${ENVS:-12}
OUT=${OUT:-runs/t12}
TEACHER_DIR=${TEACHER_DIR:-$OUT/expert_dev}
SFT_DATA=${SFT_DATA:-$OUT/sft.jsonl}
RFT_DATA=${RFT_DATA:-$OUT/rft.jsonl}
RFT_K=${RFT_K:-8}
RFT_TEMP=${RFT_TEMP:-0.7}
RFT_MIN_SCORE=${RFT_MIN_SCORE:-0.85}
WEAK_SCENARIOS=${WEAK_SCENARIOS:-"cw_parts_wait cf_incipient_defer"}
SERVING=${SERVING:-"LoRA keep_think, fp8 KV cache"}
GPU=${GPU:-"A100 40 GB"}
SERVER=${SERVER:-"vLLM 0.32.0"}
CONTEXT=${CONTEXT:-40960}
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-http://localhost:8001/v1}
export OPENAI_API_KEY=${OPENAI_API_KEY:-none}

variants_for() {
  uv run python -c "
from assetopsgym.server.scenarios import SUITE
mode = '$1'
weak = set('$WEAK_SCENARIOS'.split())
if mode == 'all':
    xs = [v.id for v in SUITE]
elif mode == 'base':
    xs = [v.id for v in SUITE if v.id.endswith('.base')]
elif mode == 'shift':
    xs = [v.id for v in SUITE if not v.id.endswith('.base')]
elif mode == 'weak':
    xs = [v.id for v in SUITE if v.scenario in weak]
else:
    raise SystemExit(f'unknown mode {mode}')
print(' '.join(xs))"
}

check_gym() {
  curl -sf http://localhost:8000/health >/dev/null ||
    { echo "no gym on :8000 (MAX_CONCURRENT_ENVS=$ENVS uv run server)"
      exit 1; }
}

check_model() {
  curl -sf "${OPENAI_BASE_URL%/v1}/v1/models" >/dev/null ||
    { echo "no model server at $OPENAI_BASE_URL"; exit 1; }
}

run_eval() {
  local scope=$1 seeds=$2 dir=$3 tag=$4
  check_gym; check_model
  if [ -f "$dir/batch.json" ]; then
    echo "done already, skipping: $dir"
    return
  fi
  rm -rf "$dir" && mkdir -p "$dir"
  read -r -a VARS <<< "$(variants_for "$scope")"
  local eps=$(( ${#VARS[@]} * seeds ))
  echo "== T12 $scope eval: $eps episodes ($ENVS streams) -> $dir"
  AOG_PROFILE_DIR=$dir \
  WANDB_RUN_NAME="t12 $MODEL $scope" \
    uv run python -m assetopsgym.rollouts \
      --agent tool_loop --model "$MODEL" --envs "$ENVS" \
      --episodes "$eps" --variant "${VARS[@]}" --seed0 2000 \
      --tag optimized --tags t12 "$tag" "envs$ENVS" \
      --serving "$SERVING" --gpu "$GPU" --server "$SERVER" \
      --context "$CONTEXT" --gpus 1 \
      --vllm-metrics "${OPENAI_BASE_URL%/v1}/metrics" \
      > "$dir/batch.tmp"
  if ! grep -q '"errors": \[\]' "$dir/batch.tmp"; then
    echo "episodes failed, see $dir/batch.tmp"; exit 1
  fi
  mv "$dir/batch.tmp" "$dir/batch.json"
  uv run python -m assetopsgym.eval_table "$dir/episodes.jsonl" \
    --csv "$dir/table.csv" > "$dir/table.md"
  echo "wrote $dir/table.md"
}

case ${1:-} in
  teacher)
    check_gym
    mkdir -p "$TEACHER_DIR"
    read -r -a VARS <<< "$(variants_for all)"
    eps=$(( ${#VARS[@]} * 5 ))
    AOG_PROFILE_DIR=$TEACHER_DIR \
      uv run python -m assetopsgym.expert_agent \
        --envs "$ENVS" --episodes "$eps" --seed0 1000 \
        --variant "${VARS[@]}"
    uv run python t12/build_sft.py "$TEACHER_DIR" --min-score 0.5 \
      -o "$SFT_DATA" ;;
  eval)
    run_eval base "${SEEDS:-10}" "$OUT/eval_base" eval_base ;;
  shift)
    run_eval shift "${SEEDS:-3}" "$OUT/eval_shift" eval_shift ;;
  rft-sample)
    check_gym; check_model
    read -r -a VARS <<< "$(variants_for weak)"
    eps=$(( ${#VARS[@]} * 5 ))  # dev seeds 1000-1004
    for k in $(seq 1 "$RFT_K"); do
      dir=$OUT/rft_sample/k$k
      if [ -f "$dir/batch.json" ]; then
        echo "done already: $dir"; continue
      fi
      rm -rf "$dir" && mkdir -p "$dir"
      echo "== RFT sample $k/$RFT_K: $eps episodes at T=$RFT_TEMP"
      AOG_PROFILE_DIR=$dir \
        uv run python -m assetopsgym.rollouts \
          --agent search --width 1 --gate always \
          --temperature "$RFT_TEMP" --model "$MODEL" \
          --envs "$ENVS" --episodes "$eps" \
          --variant "${VARS[@]}" --seed0 1000 \
          --tag optimized --tags t12 rft_sample \
          --serving "$SERVING" --gpu "$GPU" --server "$SERVER" \
          --context "$CONTEXT" --gpus 1 \
          > "$dir/batch.json"
    done ;;
  rft-data)
    uv run python t12/build_sft.py "$TEACHER_DIR" \
      "$OUT"/rft_sample/k* --min-score "$RFT_MIN_SCORE" \
      -o "$RFT_DATA" ;;
  *)
    sed -n '2,10p' "$0"; exit 1 ;;
esac
