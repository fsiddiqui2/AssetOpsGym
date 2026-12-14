"""Timing instrumentation for AssetOpsGym rollouts (T10).

Every stage of a rollout is a Span: the environment step, each MCP tool call (a
gym tool or a proxied AssetOpsBench server call), the simulator's tick loop, the
CouchDB writes that mirror it, and on the agent side each LLM request. A Profiler
collects the spans of one episode and folds them into the numbers the report
needs: wall time per stage, tokens per simulated hour, simulated hours per wall
second, and the LLM / environment split.

    from assetopsgym.profiling import Profiler

    prof = Profiler(episode_id="...")
    with prof.span("llm.chat", prompt_tokens=812, completion_tokens=40):
        ...
    prof.summary()          # dict, JSON-serializable
    prof.emit(variant="refleak_mid", model="...")   # JSONL + W&B sinks, when configured

Always on: a span costs two perf_counter reads and a list append, so the server
and the agent wrap their stages unconditionally. Sinks are opt-in by environment:

    AOG_PROFILE_DIR=runs/     append one JSON line per episode to <dir>/profile.jsonl
    WANDB_PROJECT=assetopsgym log the flattened summary to Weights & Biases
                              (needs `uv sync --extra profile`; WANDB_RUN_NAME, WANDB_MODE
                              and the rest of wandb's own environment apply)

Span names are dotted; the first segment is the stage. The ones the code emits:

    env.reset   env.step   env.end          server side, per OpenEnv call
    tool.<name>                             the gym's own tool bodies (advance_time, ...)
    sim.advance                             the pure simulator (attrs: sim_hours, rows)
    sim.run_to_end                          finish()'s fast-forward (attrs: sim_hours_skipped)
    couch.write_rows  couch.flush_wo        flush_wo: WO docs, per write/advance
    mcp.aob                                 a proxied AssetOpsBench call (attrs: server, tool)
    llm.chat                                agent side (attrs: prompt_tokens, completion_tokens)
    client.step                             agent side, one env.step over HTTP (attrs: tool)
    agent.round                             one Plan-Execute run (attrs: round, steps)

GPU utilisation and memory come from `GPUSampler`, which polls nvidia-smi on the
serving host; on a machine without one it reports `available: False`.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator


@dataclass
class Span:
    name: str
    start: float
    end: float = 0.0
    parent: str | None = None
    thread: int = 0
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return self.end - self.start

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)


def _pct(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


class Profiler:
    """Collects spans for one episode; thread-safe; nesting is tracked per thread."""

    def __init__(self, episode_id: str | None = None, max_spans: int = 200_000):
        self.max_spans = max_spans
        self._lock = threading.Lock()
        self._local = threading.local()
        self.reset(episode_id)

    def reset(self, episode_id: str | None = None) -> None:
        with self._lock:
            self.episode_id = episode_id
            self.spans: list[Span] = []
            self.dropped = 0
            self.t0 = time.perf_counter()
            self.meta: dict[str, Any] = {}

    # ---- recording ----------------------------------------------------------
    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        s = Span(name, time.perf_counter(), parent=stack[-1] if stack else None,
                 thread=threading.get_ident(), attrs=attrs)
        stack.append(name)
        try:
            yield s
        finally:
            s.end = time.perf_counter()
            stack.pop()
            with self._lock:
                if len(self.spans) < self.max_spans:
                    self.spans.append(s)
                else:
                    self.dropped += 1

    def timed(self, name: str, **attrs: Any) -> Callable:
        """Decorator form of span()."""
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a, **kw):
                with self.span(name, **attrs):
                    return fn(*a, **kw)
            return wrapper
        return deco

    def add(self, name: str, seconds: float, **attrs: Any) -> None:
        """Record a span measured elsewhere (e.g. a server-reported latency)."""
        now = time.perf_counter()
        with self._lock:
            if len(self.spans) < self.max_spans:
                self.spans.append(Span(name, now - seconds, now, attrs=attrs))
            else:
                self.dropped += 1

    # ---- folding ------------------------------------------------------------
    def total(self, prefix: str) -> float:
        with self._lock:
            return sum(s.seconds for s in self.spans if s.name == prefix or s.name.startswith(prefix + "."))

    def attr_sum(self, key: str) -> float:
        with self._lock:
            return sum(float(s.attrs[key]) for s in self.spans if isinstance(s.attrs.get(key), (int, float)))

    def summary(self) -> dict:
        with self._lock:
            spans = list(self.spans)
            wall = (max((s.end for s in spans), default=self.t0) - self.t0)
            meta, episode_id, dropped = dict(self.meta), self.episode_id, self.dropped
        by_name: dict[str, dict] = {}
        groups: dict[str, list[float]] = {}
        for s in spans:
            groups.setdefault(s.name, []).append(s.seconds)
        for name, vals in sorted(groups.items()):
            vals.sort()
            by_name[name] = {"count": len(vals), "seconds": round(sum(vals), 4),
                             "mean_ms": round(1000 * sum(vals) / len(vals), 2),
                             "p50_ms": round(1000 * _pct(vals, 0.5), 2),
                             "p95_ms": round(1000 * _pct(vals, 0.95), 2),
                             "max_ms": round(1000 * vals[-1], 2)}

        def tot(prefix: str) -> float:
            return sum(s.seconds for s in spans if s.name == prefix or s.name.startswith(prefix + "."))

        def asum(key: str) -> float:
            return sum(float(s.attrs[key]) for s in spans if isinstance(s.attrs.get(key), (int, float)))

        llm_s, env_s = tot("llm"), (tot("client.step") or tot("env.step"))
        sim_hours = asum("sim_hours")
        prompt, completion = asum("prompt_tokens"), asum("completion_tokens")
        tokens = prompt + completion
        derived = {
            "wall_s": round(wall, 3),
            "llm_s": round(llm_s, 3), "env_s": round(env_s, 3),
            "sim_s": round(tot("sim"), 3), "couch_s": round(tot("couch"), 3), "aob_s": round(tot("mcp"), 3),
            "llm_fraction": round(llm_s / (llm_s + env_s), 3) if llm_s + env_s else None,
            "sim_hours": round(sim_hours, 2),
            # fast-forwarded by finish(); no agent turns spent on it
            "sim_hours_skipped": round(asum("sim_hours_skipped"), 2),
            "sim_hours_per_wall_s": round(sim_hours / wall, 3) if wall else None,
            "llm_calls": sum(1 for s in spans if s.name.startswith("llm.")),
            "tool_calls": sum(1 for s in spans if s.name in ("client.step", "env.step")),
            "prompt_tokens": int(prompt), "completion_tokens": int(completion),
            # of prompt_tokens, on providers that report a cache
            "cache_read_tokens": int(asum("cache_read_tokens")),
            "cache_write_tokens": int(asum("cache_write_tokens")),
            "tokens_per_sim_hour": round(tokens / sim_hours, 1) if sim_hours else None,
            "tokens_per_llm_s": round(tokens / llm_s, 1) if llm_s else None,
        }
        return {"episode_id": episode_id, "meta": meta, "derived": derived, "by_name": by_name,
                "spans": len(spans), "dropped": dropped}

    # ---- sinks --------------------------------------------------------------
    def emit(self, **extra: Any) -> dict:
        """Fold, then write to every configured sink. Returns the summary."""
        self.meta.update(extra)
        s = self.summary()
        d = os.environ.get("AOG_PROFILE_DIR")
        if d:
            path = Path(d)
            path.mkdir(parents=True, exist_ok=True)
            with open(path / "profile.jsonl", "a") as f:
                f.write(json.dumps(s, default=str) + "\n")
        run = wandb_run()
        if run is not None:
            run.log(flatten({"profile": {"derived": s["derived"], "by_name": s["by_name"], **s["meta"]}}))
        return s


def flatten(d: dict, prefix: str = "", sep: str = "/") -> dict:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key, sep))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
    return out


RUN_TAGS = ("baseline", "optimized")  # what a batch is compared as


@dataclass(frozen=True, slots=True)
class RunConfig:
    """What a batch of rollouts ran: the W&B run's config, and
    `tag` plus `tags` its tags."""
    tag: str  # one of RUN_TAGS
    tags: tuple[str, ...]
    agent: str
    model: str
    envs: int
    episodes: int  # asked for
    variants: tuple[str | None, ...]  # None: the server picks
    seed0: int
    limit: int  # turns or rounds
    # the model server's side, which the runner cannot see
    serving: str | None  # its flags, free text
    gpu: str | None  # e.g. "RTX A6000 48 GB, ins093"
    server: str | None  # e.g. "vLLM 0.32.0+cu129"
    context: int | None  # the served model's limit, tokens


_wandb_run: Any = None
_wandb_tried = False


def wandb_run(config: RunConfig | None = None):
    """The process-wide W&B run, started on first use when
    WANDB_PROJECT is set; else None. `config` describes and tags
    it, so it must come with the first use."""
    global _wandb_run, _wandb_tried
    if _wandb_run is not None or _wandb_tried:
        if config is not None:
            raise RuntimeError("the W&B run was started before "
                               "its config was given")
        return _wandb_run
    _wandb_tried = True
    if not os.environ.get("WANDB_PROJECT"):
        return None
    try:
        import wandb
    except ImportError:
        return None
    # outputs/: openenv validate skips it; wandb/ holds symlinks it rejects
    _wandb_run = wandb.run or wandb.init(project=os.environ["WANDB_PROJECT"], job_type="profile",
                                         dir=os.environ.get("WANDB_DIR", "outputs"),
                                         config={k: v for k, v in os.environ.items() if k.startswith("AOG_")})
    if config is not None:
        _wandb_run.tags = (*_wandb_run.tags, config.tag,
                           *config.tags)
        _wandb_run.config.update(asdict(config))
    return _wandb_run


def log_episodes(run, directory: Path) -> None:
    """Upload a batch's AOG_PROFILE_DIR (episodes.jsonl,
    profile.jsonl, transcripts/) to its W&B run as one artifact.
    Give each batch its own directory: all of it is uploaded."""
    import wandb
    art = wandb.Artifact(f"episodes-{run.id}", type="episodes")
    art.add_dir(str(directory))
    run.log_artifact(art)


class GPUSampler:
    """Polls nvidia-smi for utilisation and memory on a background thread.

        g = GPUSampler(interval_s=1.0).start()
        ...
        g.stop(); g.summary()  # {"available": True, "samples": n, "util_mean": .., "mem_used_mb_max": ..}

    W&B's own system metrics cover the same thing when the run lives on the GPU host; this
    is for runs where the agent and the environment sit on a machine other than the server.
    """

    QUERY = "--query-gpu=index,utilization.gpu,memory.used,memory.total"

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self.available = shutil.which("nvidia-smi") is not None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> list[dict]:
        if not self.available:
            return []
        try:
            out = subprocess.run(["nvidia-smi", self.QUERY, "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            self.available = False
            return []
        rows = []
        for line in out.strip().splitlines():
            try:
                idx, util, used, total = (float(x) for x in line.split(","))
            except ValueError:
                continue
            rows.append({"t": time.time(), "gpu": int(idx), "util": util, "mem_used_mb": used, "mem_total_mb": total})
        return rows

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.extend(self.sample_once())
            self._stop.wait(self.interval_s)

    def start(self) -> "GPUSampler":
        if self.available and self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.interval_s + 5)

    def summary(self) -> dict:
        if not self.samples:
            return {"available": self.available, "samples": 0}
        return gpu_summary(self.samples)


@dataclass(frozen=True, slots=True)
class VllmWork:
    """What a vLLM server did between two scrapes of its /metrics:
    where request time went inside the server, and its cache."""
    requests: int
    queue_s: float  # waiting for a slot in the batch
    prefill_s: float  # reading the prompt
    decode_s: float  # generating
    ttft_mean_s: float | None  # time to first token
    e2e_mean_s: float | None  # whole request, as the server saw it
    prompt_tokens: int
    cached_prompt_tokens: int  # served from the prefix cache
    generation_tokens: int
    decode_tokens_per_s: float | None


def scrape(url: str, api_key: str | None) -> dict[str, float]:
    """A Prometheus /metrics page as {sample name: value}, summed
    over label sets; histogram buckets are left out."""
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = line.rsplit(" ", 1)
        name = key.partition("{")[0]
        if not name.endswith("_bucket"):
            out[name] = out.get(name, 0.0) + float(value)
    return out


def vllm_work(before: dict[str, float],
              after: dict[str, float]) -> VllmWork:
    def d(name: str) -> float:
        return after[f"vllm:{name}"] - before.get(f"vllm:{name}", 0.0)

    n = d("e2e_request_latency_seconds_count")
    decode, gen = d("request_decode_time_seconds_sum"), d("generation_tokens_total")
    return VllmWork(
        requests=int(n),
        queue_s=round(d("request_queue_time_seconds_sum"), 2),
        prefill_s=round(d("request_prefill_time_seconds_sum"), 2),
        decode_s=round(decode, 2),
        ttft_mean_s=(round(d("time_to_first_token_seconds_sum") / n, 3)
                     if n else None),
        e2e_mean_s=(round(d("e2e_request_latency_seconds_sum") / n, 3)
                    if n else None),
        prompt_tokens=int(d("prompt_tokens_total")),
        cached_prompt_tokens=int(d("prompt_tokens_cached_total")),
        generation_tokens=int(gen),
        decode_tokens_per_s=round(gen / decode, 1) if decode else None)


def gpu_summary(samples: list[dict]) -> dict:
    """Utilisation and memory over GPU samples (at least one)."""
    util = [s["util"] for s in samples]
    mem = [s["mem_used_mb"] for s in samples]
    return {"available": True, "samples": len(samples), "gpus": len({s["gpu"] for s in samples}),
            "util_mean": round(sum(util) / len(util), 1), "util_max": max(util),
            "mem_used_mb_mean": round(sum(mem) / len(mem)), "mem_used_mb_max": max(mem),
            "mem_total_mb": samples[-1]["mem_total_mb"]}


def read_gpu_log(path: Path, start: float, end: float) -> list[dict]:
    """The samples a serving host logged (infra/serve.sh with
    GPU_LOG) between two epoch times: lines of
    `epoch, index, util %, MiB used, MiB total`. The two machines'
    clocks must agree. A last line still being written is left
    out; any other line that does not parse raises."""
    text = path.read_text()
    lines = text.splitlines()
    if text and not text.endswith("\n"):
        lines = lines[:-1]
    rows = []
    for line in lines:
        t, idx, util, used, total = (float(x) for x in line.split(","))
        if start <= t <= end:
            rows.append({"t": t, "gpu": int(idx), "util": util,
                         "mem_used_mb": used, "mem_total_mb": total})
    return rows
