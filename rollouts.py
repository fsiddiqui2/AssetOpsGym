"""Many episodes at once, and rollouts per GPU-hour.

    MAX_CONCURRENT_ENVS=16 uv run server &
    uv run python -m assetopsgym.rollouts --agent tool_loop \\
      --envs 16 --episodes 64 --variant refleak_mid --model ... \\
      --tag baseline --serving "fp8 kv cache, max-num-seqs 10"

--envs worker threads each keep one session open (one
AssetOpsBench server pair) and take episodes from a shared
queue; episode i runs variant i mod V with seed
seed0 + i div V. Every episode still emits its own profile;
this adds the batch line. Run the plan-execute agents in
AssetOpsBench's environment (see plan_execute.py).

GPU-hours are this host's GPUs times the wall time. With the
model served elsewhere (a cluster node behind a tunnel), pass
--gpu-log with a copy of the log infra/serve.sh writes there
(GPU_LOG): the batch's utilisation, memory and GPU count come
from the samples inside its time window. --gpus gives the count
alone; without any of these only rollouts per hour is reported.

With WANDB_PROJECT set the batch is one W&B run, tagged --tag
(baseline or optimized) and any --tags, with the batch's
settings and the model server's side, which the runner cannot
see (--serving for its flags as free text, --gpu, --server,
--context), as its config. With AOG_PROFILE_DIR also set, that
directory (the episodes and transcripts) is uploaded to the run
as an artifact, so give each batch its own.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, ContextManager

from assetopsgym.profiling import (RUN_TAGS, GPUSampler, Profiler,
                                   RunConfig, VllmWork, flatten,
                                   gpu_summary, log_episodes,
                                   read_gpu_log, scrape,
                                   vllm_work, wandb_run)

# agent name -> its module (run_episode, make_client, NAME,
# DEFAULT_LIMIT). The claude_ ones run on Claude's Messages API.
AGENTS = {"tool_loop": "assetopsgym.agent",
          "plan_execute": "assetopsgym.plan_execute",
          "claude_tool_loop": "assetopsgym.claude_agent",
          "claude_plan_execute": "assetopsgym.claude_plan_execute",
          "search": "assetopsgym.search_agent",
          "memory": "assetopsgym.memory_agent",
          "reflect": "assetopsgym.reflect_agent",
          "rule_check": "assetopsgym.rule_check_agent",
          "daily": "assetopsgym.daily_agent",
          "drift_check": "assetopsgym.drift_check_agent"}
# agents with settings of their own: each module has add_args,
# from_args (-> a config with .label) and run_episode(config=)
CONFIGURABLE = ("search", "memory", "reflect", "rule_check",
                "daily", "drift_check")


@dataclass(frozen=True, slots=True)
class Job:
    variant: str | None  # None: the server picks by seed
    seed: int


@dataclass(frozen=True, slots=True)
class Batch:
    agent: str
    model: str
    envs: int
    episodes: int  # finished
    errors: tuple[str, ...]  # one per episode that raised
    started: float  # epoch seconds, to line up other logs
    wall_s: float  # includes opening the sessions
    rollouts_per_hour: float
    rollouts_per_gpu_hour: float | None  # None: no GPU here
    mean_score: float | None
    llm_s: float  # summed over episodes
    env_s: float
    prompt_tokens: int
    completion_tokens: int
    gpu: dict  # GPUSampler.summary()
    vllm: VllmWork | None  # with --vllm-metrics


def jobs(variants: list[str | None], episodes: int,
         seed0: int) -> list[Job]:
    v = len(variants)
    return [Job(variants[i % v], seed0 + i // v)
            for i in range(episodes)]


def run_batch(todo: list[Job], envs: int,
              open_env: Callable[[], ContextManager],
              run_one: Callable[[Any, Job], dict]
              ) -> tuple[list[dict], list[str], float]:
    """The episode summaries, the errors and the wall seconds.
    An episode that raises is recorded and its worker goes on."""
    q: queue.SimpleQueue[Job] = queue.SimpleQueue()
    for job in todo:
        q.put(job)
    done: list[dict] = []
    errors: list[str] = []

    def work() -> None:
        with open_env() as env:
            while True:
                try:
                    job = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    done.append(run_one(env, job))
                except Exception as e:  # recorded, not skipped
                    errors.append(f"{job}: {e!r}")

    t0 = time.perf_counter()
    with ThreadPoolExecutor(envs) as pool:
        for f in [pool.submit(work) for _ in range(envs)]:
            f.result()
    return done, errors, time.perf_counter() - t0


def fold(agent: str, model: str, envs: int, done: list[dict],
         errors: list[str], started: float, wall_s: float,
         gpu: dict, vllm: VllmWork | None) -> Batch:
    n = len(done)
    per_hour = 3600 * n / wall_s
    scores = [d["score"] for d in done if d["score"] is not None]
    return Batch(
        agent=agent, model=model, envs=envs, episodes=n,
        errors=tuple(errors), started=round(started, 1),
        wall_s=round(wall_s, 2),
        rollouts_per_hour=round(per_hour, 2),
        rollouts_per_gpu_hour=(round(per_hour / gpu["gpus"], 2)
                               if gpu.get("gpus") else None),
        mean_score=(round(sum(scores) / len(scores), 4)
                    if scores else None),
        llm_s=round(sum(d["seconds"]["llm"] for d in done), 1),
        env_s=round(sum(d["seconds"]["env"] for d in done), 1),
        prompt_tokens=sum(d["tokens"]["prompt"] for d in done),
        completion_tokens=sum(d["tokens"]["completion"]
                              for d in done),
        gpu=gpu, vllm=vllm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=list(AGENTS), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--envs", type=int, default=1)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--variant", nargs="*", default=[None])
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--limit", type=int, default=None,
                   help="turns (tool loops) or rounds (plan-execute)")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--gpus", type=int, default=None,
                   help="GPUs serving the model, if not this host's")
    p.add_argument("--gpu-log", type=Path, default=None,
                   help="a copy of the serving host's GPU_LOG")
    p.add_argument("--vllm-metrics", default=None,
                   help="the vLLM server's /metrics URL: the batch "
                   "records what the server did meanwhile")
    p.add_argument("--tag", choices=RUN_TAGS, required=True,
                   help="the W&B run's tag: what it is compared as")
    p.add_argument("--tags", nargs="*", default=[],
                   help="more W&B tags")
    p.add_argument("--serving", default=None,
                   help="the model server's configuration, free "
                   "text for the W&B config")
    p.add_argument("--gpu", default=None,
                   help="the serving GPU and node, for the config")
    p.add_argument("--server", default=None,
                   help="the model server and its version")
    p.add_argument("--context", type=int, default=None,
                   help="the served model's context, tokens")
    from assetopsgym import AssetOpsGymEnv
    for name in CONFIGURABLE:
        importlib.import_module(AGENTS[name]).add_args(
            p.add_argument_group(f"--agent {name}"))
    a = p.parse_args()

    mod = importlib.import_module(AGENTS[a.agent])
    if mod.NAME != a.agent:
        raise RuntimeError(f"{AGENTS[a.agent]} is {mod.NAME!r}")
    limit = a.limit or mod.DEFAULT_LIMIT
    llm = mod.make_client()
    run_episode, label = mod.run_episode, a.agent
    if a.agent in CONFIGURABLE:
        config = mod.from_args(a)
        run_episode = partial(mod.run_episode, config=config)
        label = config.label
    # before the first episode's profile starts the run untagged
    run = wandb_run(RunConfig(
        tag=a.tag, tags=tuple(a.tags), agent=label,
        model=a.model, envs=a.envs, episodes=a.episodes,
        variants=tuple(a.variant), seed0=a.seed0, limit=limit,
        serving=a.serving, gpu=a.gpu, server=a.server,
        context=a.context))

    def open_env():
        return AssetOpsGymEnv(base_url=a.url,
                              message_timeout_s=300).sync()

    def run_one(env, job: Job) -> dict:
        return run_episode(env, llm, a.model, job.variant,
                           limit, Profiler(), job.seed)

    key = os.environ.get("OPENAI_API_KEY")
    before = scrape(a.vllm_metrics, key) if a.vllm_metrics else None
    gpu = GPUSampler().start()
    started = time.time()
    done, errors, wall_s = run_batch(
        jobs(a.variant, a.episodes, a.seed0), a.envs,
        open_env, run_one)
    gpu.stop()
    seen = gpu.summary()
    if a.gpu_log:
        seen = gpu_summary(read_gpu_log(a.gpu_log, started,
                                        started + wall_s))
    elif a.gpus:
        seen = {**seen, "gpus": a.gpus}
    work = (vllm_work(before, scrape(a.vllm_metrics, key))
            if a.vllm_metrics else None)
    batch = asdict(fold(label, a.model, a.envs, done, errors,
                        started, wall_s, seen, work))
    if run is not None:
        run.log(flatten({"batch": batch}))
        saved = os.environ.get("AOG_PROFILE_DIR")
        if saved:
            log_episodes(run, Path(saved))
    print(json.dumps(batch, indent=2))


if __name__ == "__main__":
    main()
