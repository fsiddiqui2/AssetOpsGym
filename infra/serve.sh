#!/usr/bin/env bash
# OpenAI-compatible API on :8001 (the gym keeps :8000).
# SERVER_MODE=vllm (default) runs vLLM; SERVER_MODE=hf runs the
# unoptimized single-request Hugging Face transformers baseline.
# Optional env vars: GPU_LOG, NSYS_SESSION, TORCH_PROFILER_DIR.
# Extra args go to the server (--attention-backend FLASHINFER).
set -euo pipefail
SERVER_MODE=${SERVER_MODE:-vllm}
VLLM=${VLLM:-0.33.0}
MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
RUN=${VLLM_RUN:-uvx --python 3.12 --from vllm==$VLLM}
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null ||
  curl -LsSf https://astral.sh/uv/install.sh | sh

if [ -n "${GPU_LOG:-}" ]; then
  Q=index,utilization.gpu,memory.used,memory.total
  ( while sleep 1; do
      nvidia-smi --query-gpu=$Q --format=csv,noheader,nounits |
        sed "s/^/$(date +%s), /"
    done >> "$GPU_LOG" ) &
  trap "kill $! 2>/dev/null" EXIT
fi

# Nsight Systems, interactive: the server runs under a named
# session and `nsys start/stop --session=<name>` (as root, see
# profile_gpu.sh nsys) records a window. The name is new on
# every start (a killed server leaves its name "in use") and
# is written to $NSYS_SESSION. Not with TORCH_PROFILER_DIR:
# both profilers hook CUPTI.
PREFIX=()
if [ -n "${NSYS_SESSION:-}" ]; then
  export PATH=$PATH:/usr/local/cuda/bin
  session=aog$(date +%s)
  echo "$session" > "$NSYS_SESSION"
  PREFIX=(nsys launch "--session-new=$session"
          -t cuda,nvtx --trace-fork-before-exec=true
          # vLLM decodes inside CUDA graphs; the default
          # traces a graph as one event, without its kernels
          --cuda-graph-trace=node)
fi

if [ "$SERVER_MODE" = "hf" ]; then
  SCRIPT=/opt/hf_serve.py
  [ -f "$SCRIPT" ] || SCRIPT="$(dirname "$0")/hf_serve.py"
  HF_RUN=${HF_RUN:-uvx --python 3.12 --with torch \
    --with transformers --with accelerate --with jinja2 \
    --with fastapi --with uvicorn}
  exec "${PREFIX[@]}" $HF_RUN python "$SCRIPT" \
    --model "$MODEL" --port 8001 "$@"
fi

# An fp8 KV cache or FlashInfer backend compiles CUDA kernels at
# start; fix the PyPI cu13 header check and libcudart.so symlink.
if [ -z "${VLLM_RUN:-}" ]; then
  cuda=$($RUN python -c "import nvidia
print(list(nvidia.__path__)[0] + '/cu13/lib')")
  mkdir -p "$HOME/.cache/aog-cuda"
  ln -sf "$(ls "$cuda"/libcudart.so.* | head -1)" \
    "$HOME/.cache/aog-cuda/libcudart.so"
  export LIBRARY_PATH=$HOME/.cache/aog-cuda
  export NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK
fi

# vLLM >= 0.14 takes the profiler as flags, not env vars; the
# flags also register /start_profile and /stop_profile. No
# stacks: they multiply the trace size.
PROF=()
if [ -n "${TORCH_PROFILER_DIR:-}" ]; then
  mkdir -p "$TORCH_PROFILER_DIR"
  PROF=(--profiler-config.profiler=torch
    "--profiler-config.torch_profiler_dir=$TORCH_PROFILER_DIR"
    --profiler-config.torch_profiler_with_stack=false)
fi

# Qwen3 thinks before every answer unless told not to; $@ can
# override --default-chat-template-kwargs later on the CLI.
THINK=()
case $MODEL in *Qwen3*) THINK=(--default-chat-template-kwargs
  '{"enable_thinking": false}') ;; esac

"${PREFIX[@]}" $RUN vllm serve \
  "$MODEL" --port 8001 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  "${THINK[@]}" "${PROF[@]}" "$@"
