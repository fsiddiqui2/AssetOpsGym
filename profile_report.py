"""T10's profiling report: where each agent's time and tokens go.

    uv run python -m assetopsgym.profile_report runs/t9_exp1 runs/t9_exp2
    uv run python -m assetopsgym.profile_report runs/t9_* \\
      --gpu-log runs/gpu.log

Reads, from each run directory, the episodes.jsonl the agents write
(AOG_PROFILE_DIR) and the batch line rollouts.py prints at the end
of <agent>.log (infra/t9.sh). Prints markdown tables:

1. time per episode: wall, LLM vs environment, and inside the
   environment the simulator, CouchDB and the AssetOpsBench MCP
   calls (server side);
2. work per episode: turns, LLM calls, prompt and completion
   tokens, tokens per simulated hour, days the agent drove itself,
   simulated hours per wall second;
3. latency per stage: pooled call count, mean, the median of the
   episodes' p50 and the largest p95;
4. per finished batch: rollouts per hour; with a vLLM /metrics
   scrape (rollouts.py --vllm-metrics) the server's queue /
   prefill / decode split and prefix-cache hit rate; with
   --gpu-log (lines of infra/serve.sh's GPU_LOG format) the GPU
   utilisation and peak memory inside the batch's time window.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from assetopsgym.profiling import gpu_summary, read_gpu_log

# stages worth a latency row: agent side, then server side
STAGES = ("llm.chat", "llm.sample", "llm.judge", "llm.notes",
          "llm.critique", "client.reset", "client.step", "env.step",
          "mcp.aob", "couch.write_rows", "sim.advance")


@dataclass(frozen=True, slots=True)
class Episode:
    agent: str
    derived: dict  # the agent side's Profiler fold
    server: dict  # the server side's fold ({} if missing)
    stages: dict  # by_name of both sides


@dataclass(frozen=True, slots=True)
class Batch:
    agent: str
    started: float  # epoch seconds
    wall_s: float
    episodes: int
    errors: int
    rollouts_per_hour: float
    vllm: dict  # VllmWork as a dict, {} without --vllm-metrics


def episodes(run: Path) -> list[Episode]:
    path = run / "episodes.jsonl"
    if not path.exists():
        print(f"no episodes yet: {path}", file=sys.stderr)
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        prof, server = e["profile"], e.get("server_profile") or {}
        out.append(Episode(
            e["agent"], prof["derived"], server.get("derived", {}),
            {**prof["by_name"], **server.get("by_name", {})}))
    return out


def batches(run: Path) -> list[Batch]:
    """The JSON object rollouts.py prints last in each <agent>.log;
    a log without one is a batch still running."""
    out = []
    for log in sorted(run.glob("*.log")):
        text = log.read_text()
        start = text.rfind("\n{") + 1 if "\n{" in text else (
            0 if text.startswith("{") else -1)
        if start < 0:
            print(f"no batch line yet: {log}", file=sys.stderr)
            continue
        b = json.loads(text[start:])
        out.append(Batch(b["agent"], b["started"], b["wall_s"],
                         b["episodes"], len(b["errors"]),
                         b["rollouts_per_hour"], b.get("vllm") or {}))
    return out


def _f(x: float | None, nd: int = 1) -> str:
    return "" if x is None else f"{x:,.{nd}f}"


def _avg(eps: list[Episode], key: str, server: bool = False
         ) -> float | None:
    vals = [(e.server if server else e.derived).get(key)
            for e in eps]
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def time_table(by: dict[str, list[Episode]]) -> str:
    rows = []
    for agent, eps in by.items():
        wall, llm = _avg(eps, "wall_s"), _avg(eps, "llm_s")
        rows.append([
            agent, str(len(eps)), _f(wall), _f(llm),
            _f(_avg(eps, "env_s")), _f(_avg(eps, "sim_s", True)),
            _f(_avg(eps, "couch_s", True)),
            _f(_avg(eps, "aob_s", True)),
            _f(100 * llm / wall if wall and llm is not None
               else None, 0)])
    return table(["agent", "episodes", "wall s", "LLM s", "env s",
                  "sim s", "CouchDB s", "AOB MCP s", "LLM % of wall"],
                 rows)


def work_table(by: dict[str, list[Episode]]) -> str:
    rows = []
    for agent, eps in by.items():
        prompt, calls = _avg(eps, "prompt_tokens"), _avg(eps, "llm_calls")
        hours = _avg(eps, "sim_hours")
        rows.append([
            agent, _f(_avg(eps, "tool_calls")), _f(calls),
            _f(prompt, 0), _f(_avg(eps, "completion_tokens"), 0),
            _f(prompt / calls if prompt and calls else None, 0),
            _f(_avg(eps, "tokens_per_sim_hour"), 0),
            _f(hours / 24 if hours is not None else None),
            _f(_avg(eps, "sim_hours_per_wall_s"), 2)])
    return table(["agent", "turns", "LLM calls", "prompt tok",
                  "completion tok", "prompt tok / call",
                  "tok / sim h", "days driven", "sim h / wall s"], rows)


def stage_table(by: dict[str, list[Episode]]) -> str:
    rows = []
    for agent, eps in by.items():
        for stage in STAGES:
            hits = [e.stages[stage] for e in eps if stage in e.stages]
            if not hits:
                continue
            n = sum(h["count"] for h in hits)
            secs = sum(h["seconds"] for h in hits)
            rows.append([
                agent, stage, str(n), _f(1000 * secs / n, 0),
                _f(median(h["p50_ms"] for h in hits), 0),
                _f(max(h["p95_ms"] for h in hits), 0), _f(secs, 0)])
    return table(["agent", "stage", "calls", "mean ms",
                  "p50 ms (median)", "p95 ms (max)", "total s"], rows)


def batch_table(bs: list[Batch], gpu_log: Path | None) -> str:
    rows = []
    for b in bs:
        v = b.vllm
        busy = sum(v.get(k, 0) for k in
                   ("queue_s", "prefill_s", "decode_s"))

        def share(k: str) -> str:
            return _f(100 * v[k] / busy if busy else None, 0)

        hit = (100 * v["cached_prompt_tokens"] / v["prompt_tokens"]
               if v.get("prompt_tokens") else None)
        gpu = {}
        if gpu_log:
            samples = read_gpu_log(gpu_log, b.started,
                                   b.started + b.wall_s)
            gpu = gpu_summary(samples) if samples else {}
        rows.append([
            b.agent, str(b.episodes), str(b.errors),
            _f(b.wall_s / 60), _f(b.rollouts_per_hour, 2),
            share("queue_s") if v else "", share("prefill_s") if v
            else "", share("decode_s") if v else "", _f(hit, 0),
            _f(v.get("decode_tokens_per_s"), 0),
            _f(gpu.get("util_mean")),
            _f(gpu["mem_used_mb_max"] / 1024 if gpu else None)])
    return table(["batch", "episodes", "errors", "wall min",
                  "rollouts / h", "vLLM queue %", "prefill %",
                  "decode %", "prefix-cache hit %", "decode tok/s",
                  "GPU util %", "GPU mem peak GiB"], rows)


def report(runs: list[Path], gpu_log: Path | None) -> str:
    by: dict[str, list[Episode]] = defaultdict(list)
    bs: list[Batch] = []
    for run in runs:
        for e in episodes(run):
            by[e.agent].append(e)
        bs += batches(run)
    by = dict(sorted(by.items()))
    parts = []
    if by:
        parts += ["## Time per episode (mean, seconds)",
                  time_table(by), "## Work per episode (mean)",
                  work_table(by), "## Latency per stage",
                  stage_table(by)]
    if bs:
        parts += ["## Batches", batch_table(bs, gpu_log)]
    return "\n\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path,
                   help="run directories (AOG_PROFILE_DIR)")
    p.add_argument("--gpu-log", type=Path, default=None,
                   help="infra/serve.sh GPU_LOG lines (epoch, index, "
                   "util %%, MiB used, MiB total)")
    a = p.parse_args()
    out = report(a.runs, a.gpu_log)
    if not out:
        raise SystemExit("nothing to report yet")
    print(out)


if __name__ == "__main__":
    main()
