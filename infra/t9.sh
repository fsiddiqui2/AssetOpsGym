#!/usr/bin/env bash
# T9's eval batch, from the repo root on the machine that runs
# the gym (CouchDB and ../AssetOpsBench beside it), against a
# model served on :8001 (infra/gcp.sh tunnel, or an Insomnia
# node behind ssh -L):
#   MAX_CONCURRENT_ENVS=8 uv run server      # in another tab
#   infra/t9.sh                              # then this
# Every suite base variant x SEEDS test seeds per agent, the full
# 60 days (each agent's default turn limit). Episodes go to
# $OUT/episodes.jsonl, each agent's batch line to $OUT/<agent>.log,
# the table to $OUT/table.md. A failing agent is logged and the
# next one still runs. Rerun to fill gaps: a rerun of the same
# agent, variant and seed replaces the earlier one in the table.
#   AGENTS="tool_loop memory search search_fixed"  which agents:
#   rollouts.py's names; search is adaptive K=4, search_fixed
#   the same search at a fixed K=4
#   MODEL=Qwen/Qwen3-8B  ENVS=8  SEEDS=3  SEED0=2000  OUT=runs/t9
set -u
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen3-8B}
ENVS=${ENVS:-8}
SEEDS=${SEEDS:-3}
SEED0=${SEED0:-2000}
OUT=${OUT:-runs/t9}
AGENTS=${AGENTS:-tool_loop memory search search_fixed}
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-http://localhost:8001/v1}
export OPENAI_API_KEY=${OPENAI_API_KEY:-none}
export AOG_PROFILE_DIR=$OUT
mkdir -p "$OUT"

# the suite's base variants, from the one list
read -r -a VARIANTS <<< "$(uv run python -c '
from assetopsgym.server.scenarios import SUITE
print(" ".join(v.id for v in SUITE if v.id.endswith(".base")))')"
N=$(( ${#VARIANTS[@]} * SEEDS ))
curl -sf "${OPENAI_BASE_URL%/v1}/v1/models" >/dev/null ||
  { echo "no model server at $OPENAI_BASE_URL"; exit 1; }
curl -sf http://localhost:8000/health >/dev/null ||
  { echo "no gym on :8000 (uv run server)"; exit 1; }

for agent in $AGENTS; do
  name=$agent
  case $agent in
    search) extra=(--width 4 --gate adaptive) ;;
    search_fixed) name=search; extra=(--width 4) ;;
    memory) extra=(--window 8) ;;
    *) extra=() ;;
  esac
  echo "$(date) $agent: $N episodes" | tee -a "$OUT/progress.txt"
  uv run python -m assetopsgym.rollouts --agent "$name" \
    --model "$MODEL" --envs "$ENVS" --episodes "$N" \
    --variant "${VARIANTS[@]}" --seed0 "$SEED0" --tag baseline \
    --vllm-metrics "${OPENAI_BASE_URL%/v1}/metrics" \
    ${extra[@]+"${extra[@]}"} > "$OUT/$agent.log" 2>&1 ||
    echo "$(date) $agent failed, see $OUT/$agent.log" |
      tee -a "$OUT/progress.txt"
done

uv run python -m assetopsgym.eval_table "$OUT/episodes.jsonl" \
  --csv "$OUT/table.csv" > "$OUT/table.md"
echo "$(date) all done: $OUT/table.md" | tee -a "$OUT/progress.txt"
