#!/usr/bin/env bash
# The final study's batches against one model server, each its
# own W&B run. From the repo root, with the gym up
# (MAX_CONCURRENT_ENVS=16 uv run server), the tunnel to vLLM on
# :8001 and OPENAI_API_KEY set to the server's VLLM_API_KEY:
#   infra/sweep.sh gate    10 episodes at 4 streams: does the
#                          turn budget make the model act?
#   infra/sweep.sh curve   every level in LEVELS, REPS times
# One server configuration per invocation; name it:
#   CONFIG=fp8 SERVING="--kv-cache-dtype fp8" LEVELS="8 12 16" \
#     infra/sweep.sh curve
# A batch that finished (its batch.json exists) is not run
# again, so a dropped tunnel costs the batch in progress only.
set -euo pipefail
CONFIG=${CONFIG:-default}  # names the runs and directories
SERVING=${SERVING:-default flags}  # the server's flags, as text
MODEL=${MODEL:-Qwen/Qwen3-8B}
AGENT=${AGENT:-tool_loop}
GPU=${GPU:-RTX A6000 48 GB}
SERVER=${SERVER:-vLLM 0.32.0+cu129}
CONTEXT=${CONTEXT:-40960}
LEVELS=${LEVELS:-1 4 8 12 16}  # episodes at once
REPS=${REPS:-3}
SEED0=${SEED0:-1000}  # development seeds; 2000 for the test set
EPS_N1=${EPS_N1:-10}  # episodes per batch at N=1
EPS_BATCH=${EPS_BATCH:-20}  # episodes per batch at N>1
OUT=${OUT:-outputs/final}
# a command that prints the server's GPU_LOG (serve.sh), e.g.
# "ssh insomnia cat AssetOpsGym/gpu-123.csv"; unset, the batch
# has rollouts per GPU-hour but no utilisation
GPU_LOG_FETCH=${GPU_LOG_FETCH:-}
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-http://localhost:8001/v1}
export WANDB_ENTITY=${WANDB_ENTITY:-hpml-projects}
export WANDB_PROJECT=${WANDB_PROJECT:-assetopsgym}
export WANDB_SILENT=true  # or its lines land in batch.json
BASES="cf_fast rl_fast cw_parts_wait rl_no_skill
       rl_masked_by_blips cf_noshow cf_remote_crew
       cf_incipient_defer healthy_quiet healthy_chatter"
VARIANTS=$(for b in $BASES; do echo "$b.base"; done)

gpu_flag=(--gpus 1)
if [ -n "$GPU_LOG_FETCH" ]; then
  mkdir -p "$OUT/$CONFIG"
  local_log=$OUT/$CONFIG/gpu.csv
  # the batch reads the samples inside its own time window
  ( while :; do
      # whole file or nothing: a failed fetch keeps the last
      if $GPU_LOG_FETCH > "$local_log.new" 2>/dev/null; then
        mv "$local_log.new" "$local_log"
      fi
      sleep 30
    done ) &
  trap "kill $! 2>/dev/null" EXIT
  gpu_flag=(--gpu-log "$local_log")
fi

# batch <name> <tag> <envs> <episodes> <extra tag>
batch() {
  local dir=$OUT/$CONFIG/$1
  if [ -f "$dir/batch.json" ]; then
    echo "done already, not run again: $dir"
    return
  fi
  rm -rf "$dir"  # a batch that died half-way starts clean
  mkdir -p "$dir"
  echo "== $CONFIG $1: $3 at once, $4 episodes"
  # shellcheck disable=SC2086
  AOG_PROFILE_DIR=$dir \
  WANDB_RUN_NAME="$MODEL $AGENT $CONFIG $1" \
    uv run python -m assetopsgym.rollouts \
      --agent "$AGENT" --model "$MODEL" --envs "$3" \
      --episodes "$4" --variant $VARIANTS --seed0 "$SEED0" \
      --tag "$2" --tags "$CONFIG" "$5" "envs$3" \
      --serving "$SERVING" --gpu "$GPU" --server "$SERVER" \
      --context "$CONTEXT" "${gpu_flag[@]}" \
      --vllm-metrics "${OPENAI_BASE_URL%/v1}/metrics" \
      > "$dir/batch.tmp"
  # an episode that raised (a dropped tunnel) makes the batch's
  # throughput wrong: stop, so it is looked at and run again
  if ! grep -q '"errors": \[\]' "$dir/batch.tmp"; then
    echo "episodes failed, see $dir/batch.tmp"; exit 1
  fi
  mv "$dir/batch.tmp" "$dir/batch.json"
  grep -E '"(rollouts_per_gpu_hour|mean_score|errors)"' \
    "$dir/batch.json"
}

case ${1:-} in
  gate)
    batch "gate-$(date +%H%M)" optimized 4 10 gate ;;
  curve)
    for rep in $(seq 1 "$REPS"); do
      for n in $LEVELS; do
        # one at a time on the default server is the baseline
        tag=optimized
        [ "$n" = 1 ] && [ "$CONFIG" = default ] && tag=baseline
        eps=$EPS_BATCH; [ "$n" = 1 ] && eps=$EPS_N1
        # fewer episodes than streams never reaches N at once
        [ "$eps" -ge "$n" ] || {
          echo "$eps episodes < $n streams: raise EPS_BATCH"
          exit 1; }
        batch "envs$n-rep$rep" "$tag" "$n" "$eps" "rep$rep"
      done
    done ;;
  *) sed -n 2,14p "$0"; exit 1 ;;
esac
