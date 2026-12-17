"""Where the GPU's time went in PyTorch Profiler traces (T15).

    uv run python infra/kernel_table.py outputs/profiles/torch_*

One row per Chrome trace (.json or .json.gz, as vLLM's and
hf_serve.py's profilers write them): the GPU kernels' summed time,
how much of the traced span they fill, each bucket's share, and
the largest kernels by name so the bucketing can be checked.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# the profiler's categories for work on the GPU
GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
# first match wins; names are CUDA kernel symbols, lower-cased
BUCKETS = (
    ("copy", re.compile(r"memcpy|memset|copy")),
    # vLLM writing new keys and values into its paged cache
    ("kv_write", re.compile(r"reshape_and_cache")),
    ("attention", re.compile(
        r"flash|fmha|attention|attn|paged|batch_decode"
        r"|batch_prefill")),
    ("gemm", re.compile(r"gemm|gemv|cutlass|xmma|matmul")),
    ("elementwise", re.compile(
        r"elementwise|vectorized|reduce|norm|rsqrt|softmax"
        r"|triton_|silu")),  # triton_*: torch.compile fusions
)
OTHER = "other"


@dataclass(frozen=True, slots=True)
class Kernel:
    name: str
    ms: float
    calls: int


@dataclass(frozen=True, slots=True)
class TraceRow:
    trace: str
    span_s: float  # first GPU event's start to the last one's end
    gpu_s: float  # summed GPU event time
    shares: dict[str, float]  # bucket -> share of gpu_s
    top: tuple[Kernel, ...]


def bucket(name: str, cat: str) -> str:
    if cat != "kernel":
        return "copy"
    low = name.lower()
    for label, pattern in BUCKETS:
        if pattern.search(low):
            return label
    return OTHER


def read_events(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def fold(trace: str, events: list[dict], top_n: int) -> TraceRow:
    """Raises on a trace with no GPU events: a CPU-only trace
    (the API server's) is not a row."""
    gpu = [e for e in events
           if e.get("cat") in GPU_CATS and "dur" in e]
    if not gpu:
        raise ValueError(f"{trace}: no GPU events")
    us: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)
    by: dict[str, float] = defaultdict(float)
    for e in gpu:
        us[e["name"]] += e["dur"]
        calls[e["name"]] += 1
        by[bucket(e["name"], e["cat"])] += e["dur"]
    total = sum(us.values())
    start = min(e["ts"] for e in gpu)
    end = max(e["ts"] + e["dur"] for e in gpu)
    top = sorted(us, key=us.get, reverse=True)[:top_n]
    return TraceRow(
        trace=trace, span_s=(end - start) / 1e6,
        gpu_s=total / 1e6,
        shares={k: v / total for k, v in sorted(by.items())},
        top=tuple(Kernel(n, us[n] / 1e3, calls[n]) for n in top))


def traces(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        if root.is_file():
            out.append(root)
            continue
        # load/: the batch's own profile and transcripts
        out += sorted(p for p in root.rglob("*")
                      if p.name.endswith((".json", ".json.gz"))
                      and "load" not in p.parts)
    return out


def print_row(r: TraceRow) -> None:
    print(f"\n{r.trace}")
    print(f"  GPU kernels {r.gpu_s:.2f} s over a {r.span_s:.2f} s "
          f"span ({100 * r.gpu_s / r.span_s:.0f}% busy)")
    print("  " + "  ".join(f"{k} {100 * v:.1f}%"
                           for k, v in r.shares.items()))
    for k in r.top:
        print(f"  {k.ms:10.1f} ms {k.calls:8d}x  {k.name[:90]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--top", type=int, default=12)
    a = p.parse_args()
    for path in traces(a.roots):
        events = read_events(path)
        if not any(e.get("cat") in GPU_CATS for e in events):
            print(f"\n{path}: CPU-only trace, left out")
            continue
        print_row(fold(str(path), events, a.top))


if __name__ == "__main__":
    main()
