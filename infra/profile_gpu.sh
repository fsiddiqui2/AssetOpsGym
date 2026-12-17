#!/usr/bin/env bash
# Capture vLLM PyTorch Profiler and Nsight Systems CUDA kernel
# traces during a live rollout window on the serving GPU (Block 3).
#
# 1. PyTorch Profiler: a WINDOW-second trace taken WARMUP seconds
#    into a batch, so the conversations are long and the trace
#    stays small. Start the server with TORCH_PROFILER_DIR set in
#    serve.env (e.g. /tmp/vllm_torch_prof), then:
#      infra/profile_gpu.sh torch bf16_n1 1
#      infra/profile_gpu.sh torch bf16_n16 16
#      infra/profile_gpu.sh torch fp8_n12 12
#    and infra/kernel_table.py on the pulled traces.
#
# 2. Nsight Systems: the same window on a server started with
#    NSYS_SESSION=/tmp/nsys_session in serve.env (not together with 1.); the
#    kernel, CUDA API and memcpy summaries land in OUT as CSV:
#      infra/profile_gpu.sh nsys fp8_n12 12
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-outputs/profiles}
MODEL=${MODEL:-Qwen/Qwen3-8B}
VM=${VM:-aog-a100}
REMOTE_TORCH_DIR=${REMOTE_TORCH_DIR:-/tmp/vllm_torch_prof}
REMOTE_NSYS_DIR=${REMOTE_NSYS_DIR:-/tmp/nsys}
NSYS=/usr/local/cuda/bin/nsys  # not on root's PATH
# where serve.sh wrote the running server's session name
NSYS_SESSION=${NSYS_SESSION:-/tmp/nsys_session}
WARMUP=${WARMUP:-120}  # s into the batch before the trace
WINDOW=${WINDOW:-45}  # s of trace
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-http://localhost:8001/v1}
export OPENAI_API_KEY=${OPENAI_API_KEY:-none}

auth_hdr=()
if [ "$OPENAI_API_KEY" != "none" ]; then
  auth_hdr=(-H "Authorization: Bearer $OPENAI_API_KEY")
fi

case ${1:-} in
  torch|nsys)
    kind=$1
    label=${2:?usage: $kind <label> <envs>}
    envs=${3:?usage: $kind <label> <envs>}
    dir=$OUT/${kind}_$label
    mkdir -p "$dir"
    dir=$(cd "$dir" && pwd)  # gcp.sh runs from infra/
    base=${OPENAI_BASE_URL%/v1}
    rep=$REMOTE_NSYS_DIR/$label
    # load only: enough episodes to keep every stream busy
    # past the window; the batch is stopped after it
    eps=$((3 * envs)); [ "$eps" -lt 4 ] && eps=4
    AOG_PROFILE_DIR=$dir/load \
      uv run python -m assetopsgym.rollouts \
        --agent tool_loop --model "$MODEL" --envs "$envs" \
        --episodes "$eps" --variant cf_fast.base rl_fast.base \
          cw_parts_wait.base healthy_chatter.base \
        --seed0 1000 --tag optimized --tags "${kind}_prof" \
          "$label" \
        --gpus 1 > "$dir/rollouts.log" 2>&1 &
    rollouts=$!
    trap 'kill $rollouts 2>/dev/null' EXIT
    sleep "$WARMUP"
    kill -0 $rollouts 2>/dev/null ||
      { echo "batch ended before the window: lower WARMUP"
        exit 1; }
    echo "== $kind profile of $label (N=$envs) for $WINDOW s"
    date +%s > "$dir/window_start"  # to cut the GPU log by
    if [ "$kind" = torch ]; then
      curl -sf -m 60 -X POST "${auth_hdr[@]}" \
        -H 'Content-Type: application/json' \
        -d "{\"profile_prefix\": \"$label\"}" \
        "$base/start_profile"
      sleep "$WINDOW"
      # returns when the trace is on the server's disk
      curl -sf -m 900 -X POST "${auth_hdr[@]}" \
        "$base/stop_profile"
    else
      VM=$VM infra/gcp.sh ssh --command "sudo mkdir -p \
        $REMOTE_NSYS_DIR && sudo $NSYS start \
        --session=\$(cat $NSYS_SESSION) -o $rep \
        --force-overwrite=true"
      sleep "$WINDOW"
      VM=$VM infra/gcp.sh ssh --command \
        "sudo $NSYS stop --session=\$(cat $NSYS_SESSION)"
    fi
    kill $rollouts
    wait $rollouts || echo "load stopped after the window"
    if [ "$kind" = torch ]; then
      VM=$VM infra/gcp.sh ssh --command \
        "sudo chmod -R a+rX $REMOTE_TORCH_DIR"
      VM=$VM infra/gcp.sh pull "$REMOTE_TORCH_DIR" "$dir/"
      VM=$VM infra/gcp.sh ssh --command \
        "sudo find $REMOTE_TORCH_DIR -type f -delete"
      traces=$dir/$(basename "$REMOTE_TORCH_DIR")
      echo "uv run python infra/kernel_table.py $traces"
    else
      # kernel and CUDA API summaries, made on the VM, and the
      # .nsys-rep for the timeline GUI
      VM=$VM infra/gcp.sh pull "$rep.nsys-rep" "$dir/"
      for r in cuda_gpu_kern_sum cuda_api_sum \
               cuda_gpu_mem_time_sum; do
        VM=$VM infra/gcp.sh ssh --command "sudo $NSYS stats \
          --report $r --format csv --output - \
          $rep.nsys-rep 2>/dev/null" > "$dir/$r.csv"
      done
      head -15 "$dir/cuda_gpu_kern_sum.csv"
    fi
    ;;
  *)
    sed -n '2,14p' "$0"; exit 1 ;;
esac
