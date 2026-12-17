"""vLLM on a Modal A100 80 GB with the T12 LoRA, rendered as it
was trained (keep_think's template, thinking off).

    export VLLM_API_KEY=...          # clients must send it
    modal deploy t12/modal_serve.py  # prints the URL
    OPENAI_BASE_URL=<URL>/v1 OPENAI_API_KEY=$VLLM_API_KEY \\
      python -m assetopsgym.rollouts --agent tool_loop \\
      --model expert ...
    modal app stop t12-serve         # else it idles out in 5 min

ADAPTER is the adapter's path in the volume aog-t12.
"""

import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ADAPTER = os.environ.get("ADAPTER", "resumed/adapter")
TEMPLATE = "/root/qwen3_keep_think.jinja"
PORT = 8001

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.33.0")  # as infra/serve.sh
    # no nvcc here for FlashInfer's JIT sampler
    .env({"HF_HOME": "/cache/hf", "ADAPTER": ADAPTER,
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "qwen3_keep_think.jinja", TEMPLATE)
)
app = modal.App("t12-serve", image=image)
hf = modal.Volume.from_name("aog-hf-cache")
vol = modal.Volume.from_name("aog-t12")
key = modal.Secret.from_dict(
    {"VLLM_API_KEY": os.environ.get("VLLM_API_KEY", "")})


@app.function(gpu="A100-80GB", memory=24576, max_containers=1,
              scaledown_window=300, timeout=3600, secrets=[key],
              volumes={"/cache": hf, "/out": vol})
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=600)
def serve():
    if not os.environ["VLLM_API_KEY"]:
        raise RuntimeError("deployed without VLLM_API_KEY")
    subprocess.Popen([
        "vllm", "serve", "Qwen/Qwen3-8B", "--port", str(PORT),
        "--enable-lora", "--max-lora-rank", "16",
        "--lora-modules", f"expert=/out/{ADAPTER}",
        # an episode is 38.5k tokens
        "--max-model-len", "40960",
        "--chat-template", TEMPLATE,
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes"])
