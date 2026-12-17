"""T12 v1 LoRA retrain + training profile on a Modal A100 80 GB.

    export SFT_DATA=/path/to/t12_sft.jsonl  # mounted, not uploaded
    modal run t12/modal_train.py --smoke     # 2 steps, ~5 min
    modal run --detach t12/modal_train.py    # 41 steps, ~2.5 h
    modal run --detach t12/modal_train.py --done 30  # finish a
        # stopped full run from its adapter_step30, into resumed/
    modal volume get aog-t12 full runs/t12_profile/
    python t12/train_profile_report.py runs/t12_profile/full

The data is runs/t12_expert_v2/sft.jsonl (t12/build_sft.py;
SFT_DATA overrides). Qwen3-8B is cached in the volume aog-hf-cache;
outputs go to the volume aog-t12 under smoke/ or full/
(AOG_HF_VOLUME, AOG_T12_VOLUME rename them).
The work is t12/profile_train.py.
"""

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = os.environ.get(
    "SFT_DATA", str(HERE.parent / "runs/t12_expert_v2/sft.jsonl"))
MODEL = "Qwen/Qwen3-8B"

# torch as infra/insomnia pins it (uv.lock has no torch); cu129
# wheels for the driver
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0",
                 index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("transformers==5.27.1", "peft==0.22.0",
                 "accelerate==1.16.0")
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": "/root/t12"})
    .add_local_file(HERE / "train_lora.py", "/root/t12/train_lora.py")
    .add_local_file(HERE / "keep_think.py", "/root/t12/keep_think.py")
    .add_local_file(HERE / "profile_train.py",
                    "/root/t12/profile_train.py")
    .add_local_file(DATA, "/root/data/sft.jsonl")
)
app = modal.App("t12-lora-profile", image=image)
HF_VOL = os.environ.get("AOG_HF_VOLUME", "aog-hf-cache")
OUT_VOL = os.environ.get("AOG_T12_VOLUME", "aog-t12")
hf = modal.Volume.from_name(HF_VOL, create_if_missing=True)
vol = modal.Volume.from_name(OUT_VOL, create_if_missing=True)


@app.function(gpu="A100-80GB", timeout=4 * 3600, memory=24576,
              volumes={"/cache": hf, "/out": vol})
def run(smoke: bool, done: int) -> dict:
    from huggingface_hub import snapshot_download

    import profile_train
    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors",
                                             "*.txt", "*.model"])
    hf.commit()
    tag = "smoke" if smoke else "resumed" if done else "full"
    return profile_train.train(
        "/root/data/sft.jsonl", MODEL, Path("/out") / tag, vol.commit,
        steps_cap=2 if smoke else 0, accum=2 if smoke else 8,
        epochs=2.0, lr=1e-4, rank=16, probe=not smoke, done=done,
        resume=Path(f"/out/full/adapter_step{done}") if done else None)


@app.local_entrypoint()
def main(smoke: bool = False, done: int = 0):
    if smoke:
        print(run.remote(smoke, done))
        return
    # spawn, not remote: a client that loses its network while
    # waiting on remote() cancels the job, even with --detach
    print(run.spawn(smoke, done).object_id)
