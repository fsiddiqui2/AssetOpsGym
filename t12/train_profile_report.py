"""Tables and plots for t12/PROFILE.md from a modal_train.py
run directory (steps.jsonl, gpu.csv, metrics.json, profile/).

    uv run --with matplotlib python t12/train_profile_report.py \
      runs/t12_profile/full --png t12
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from datetime import datetime
from pathlib import Path

PEAK = 312e12  # A100 bf16 dense FLOP/s
# Qwen3-8B
LAYERS, D, FF, KV, VOCAB = 36, 4096, 12288, 1024, 151936
N_LIN = LAYERS * (2 * D * D + 2 * D * KV + 3 * D * FF)  # 6.95e9
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def flops(tokens: int, trained: int, lora: int) -> tuple[float, float]:
    """(model FLOPs, hardware FLOPs incl. recompute) of one
    micro-batch. Frozen base: forward 2N/token, backward through
    activations 2N, no weight grads; recompute (checkpointing)
    is one more forward. Causal attention forward 2*L^2*d per
    layer (QK^T and PV, half the matrix), backward 2x that.
    LoRA: forward 2, backward 4 per param per token. lm_head
    only on trained positions (chunked loss)."""
    lin = 2 * N_LIN * tokens
    att = LAYERS * 2 * tokens ** 2 * D
    head = 2 * VOCAB * D * trained
    lo = 2 * lora * tokens
    model = 2 * lin + 3 * att + 2 * head + 3 * lo
    return model, model + lin + att + head + lo


def load(run: Path):
    steps = [json.loads(x) for x in (run / "steps.jsonl").open()]
    m = json.loads((run / "metrics.json").read_text())
    return steps, m


def phases(s: dict) -> dict[str, float]:
    rec = s["recompute_ms"]
    head_rec = s["lm_head_recompute_ms"]
    bwd = s["bwd_ms"] - rec - head_rec
    gpu = s["fwd_ms"] + s["loss_ms"] + s["bwd_ms"] + s["opt_ms"]
    return {"forward": s["fwd_ms"], "loss (lm_head + CE)": s["loss_ms"],
            "recompute (layers)": rec,
            "recompute (lm_head)": head_rec,
            "backward": bwd, "optimizer": s["opt_ms"],
            "host / sync gap": s["wall_s"] * 1000 - gpu}


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def step_table(steps, m) -> str:
    plain = [s for s in steps if not s["profiled"] and s["n"] > 0]
    prof = [s for s in steps if s["profiled"]]
    ph = {k: mean(phases(s)[k] for s in plain) for k in phases(plain[0])}
    wall = mean(s["wall_s"] for s in plain) * 1000
    out = ["| phase | ms / micro-batch | share |", "|---|---|---|"]
    for k, v in ph.items():
        out.append(f"| {k} | {v:,.0f} | {100 * v / wall:.1f}% |")
    out.append(f"| **total (wall)** | **{wall:,.0f}** | 100% |")
    pw = mean(s["wall_s"] for s in prof) * 1000 if prof else 0
    pt = mean(s["tokens"] for s in prof) if prof else 0
    out.append("")
    out.append(f"Unprofiled micro-batches: {len(plain)}, mean "
               f"{mean(s['tokens'] for s in plain):,.0f} tokens, "
               f"{wall / 1000:.2f} s. Profiled window: {len(prof)} "
               f"micro-batches, {pt:,.0f} tokens, {pw / 1000:.2f} s.")
    return "\n".join(out), ph


def throughput(steps, m) -> str:
    plain = [s for s in steps if s["n"] > 0]
    tok = sum(s["tokens"] for s in plain)
    tr = sum(s["trained"] for s in plain)
    wall = sum(s["wall_s"] for s in plain)
    mf = hf = 0.0
    for s in plain:
        a, b = flops(s["tokens"], s["trained"], m["lora_params"])
        mf, hf = mf + a, hf + b
    opt = [s for s in steps if s["opt_ms"] > 0]
    rows = [
        ("optimizer steps", f"{m['steps']} (x {m['accum']} micro-batches)"),
        ("training wall (all micro-batches)", f"{m['train_s'] / 60:.1f} min"),
        ("setup: render + checks / model load",
         f"{m['render_s']:.0f} s / {m['load_s']:.0f} s"),
        ("mean optimizer step",
         f"{mean(s['wall_s'] for s in plain) * m['accum']:.1f} s"),
        ("tokens / s (all)", f"{tok / wall:,.0f}"),
        ("trained tokens / s", f"{tr / wall:,.0f}"),
        ("model TFLOP / micro-batch (mean)", f"{mf / len(plain) / 1e12:,.0f}"),
        ("**MFU** (model FLOPs, no recompute)",
         f"**{100 * mf / wall / PEAK:.1f}%**"),
        ("HFU (incl. recompute)", f"{100 * hf / wall / PEAK:.1f}%"),
        ("optimizer step (clip + AdamW, LoRA only)",
         f"{mean(s['opt_ms'] for s in opt):.0f} ms"),
    ]
    return "\n".join(["| metric | value |", "|---|---|"]
                     + [f"| {a} | {b} |" for a, b in rows])


def memory(steps, m) -> str:
    rows = [
        ("bf16 weights + LoRA after load", m["weights_gb"]),
        ("steady allocated between micro-batches (+ grads, Adam state)",
         max(s["alloc_gb"] for s in steps)),
        ("peak allocated (activations of a micro-batch)", m["peak_alloc_gb"]),
        ("peak reserved by the caching allocator", m["max_reserved_gb"]),
    ]
    return "\n".join(["| memory | GiB |", "|---|---|"]
                     + [f"| {a} | {b:.1f} |" for a, b in rows])


def gpu_table(run: Path, png: Path | None) -> str:
    rows = list(csv.reader((run / "gpu.csv").open()))[1:]
    t = [datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
         for r in rows]
    util = [float(r[1]) for r in rows]
    mem = [float(r[3]) / 1024 for r in rows]
    pw = [float(r[4]) for r in rows]
    clk = [float(r[5]) for r in rows]
    busy = [i for i, u in enumerate(util) if u > 0]
    a, b = (busy[0], busy[-1]) if busy else (0, len(rows) - 1)
    sl = slice(a, b + 1)
    out = ["| nvidia-smi, 1 Hz, while training | mean | min | max |",
           "|---|---|---|---|"]
    for name, xs in (("utilization %", util), ("power W", pw),
                     ("SM clock MHz", clk), ("memory used GiB", mem)):
        v = xs[sl]
        out.append(f"| {name} | {mean(v):,.0f} | {min(v):,.0f} | "
                   f"{max(v):,.0f} |")
    out.append(f"\n{b - a + 1} samples.")
    if png:
        plot_gpu(t[sl], util[sl], pw[sl], mem[sl], png)
    return "\n".join(out)


def kernels(run: Path) -> tuple[str, dict[str, float]]:
    ev = json.load(gzip.open(run / "profile" / "trace.json.gz"))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    ks = [e for e in ev if e.get("cat") == "kernel"]
    iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in ks)
    busy, end = 0.0, -1.0
    for a, b in iv:
        if b > end:
            busy += b - max(a, end)
            end = b
    span = iv[-1][1] - iv[0][0]
    by: dict[str, float] = {}
    for e in ks:
        by[e["name"]] = by.get(e["name"], 0) + e["dur"]
    tot = sum(by.values())
    cat: dict[str, float] = {}
    for n, d in by.items():
        cat[kind(n)] = cat.get(kind(n), 0) + d
    out = [f"Window: {span / 1e6:.1f} s of GPU time line, kernels "
           f"busy {100 * busy / span:.1f}% of it "
           f"({(span - busy) / 1e6:.2f} s idle).", "",
           "| kernel class | GPU s | share |", "|---|---|---|"]
    for k, v in sorted(cat.items(), key=lambda x: -x[1]):
        out.append(f"| {k} | {v / 1e6:.2f} | {100 * v / tot:.1f}% |")
    out += ["", "| top kernels | class | GPU s | share | calls |",
            "|---|---|---|---|---|"]
    calls: dict[str, int] = {}
    for e in ks:
        calls[e["name"]] = calls.get(e["name"], 0) + 1
    for n, d in sorted(by.items(), key=lambda x: -x[1])[:10]:
        short = n if len(n) < 70 else n[:67] + "..."
        out.append(f"| `{short}` | {kind(n)} | {d / 1e6:.2f} | "
                   f"{100 * d / tot:.1f}% | {calls[n]} |")
    return "\n".join(out), {k: v / tot for k, v in cat.items()}


def kind(n: str) -> str:
    s = n.lower()
    if "flash_bwd" in s:
        return "attention backward (flash)"
    if "flash_fwd" in s:
        return "attention forward (flash)"
    if "gemm" in s or "cutlass" in s or "xmma" in s or "gemv" in s:
        return "GEMM (cuBLAS)"
    if "softmax" in s or "nll" in s or "cross_entropy" in s:
        return "softmax / cross-entropy"
    if "reduce" in s or "norm" in s:
        return "reductions / norms"
    if "copy" in s or "cat" in s or "fill" in s:
        return "copies / casts / fills"
    if "elementwise" in s:
        return "elementwise (mul, add, silu, rope...)"
    return "other"


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbar(items: dict[str, float], fmt: str, title: str, png: Path):
    import matplotlib.pyplot as plt
    ks = list(items)[::-1]
    vs = [items[k] for k in ks]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(ks) + 1))
    ax.barh(ks, vs, color=BLUE, height=0.6)
    for y, v in enumerate(vs):
        ax.text(v, y, " " + fmt.format(v), va="center", color=INK,
                fontsize=9)
    style(ax)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlim(0, max(vs) * 1.18)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def plot_gpu(t, util, pw, mem, png: Path):
    import matplotlib.pyplot as plt
    t0 = t[0]
    x = [(a - t0).total_seconds() / 60 for a in t]
    fig, axs = plt.subplots(3, 1, figsize=(7, 5.5), sharex=True)
    for ax, ys, lab in ((axs[0], util, "GPU utilization %"),
                        (axs[1], pw, "power W"),
                        (axs[2], mem, "memory used GiB")):
        ax.plot(x, ys, color=BLUE, linewidth=1)
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_ylabel(lab, color=INK2, fontsize=9)
    axs[2].set_xlabel("minutes into training", color=INK2, fontsize=9)
    axs[0].set_title("nvidia-smi at 1 Hz", color=INK, fontsize=11,
                     loc="left")
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--png", type=Path)
    a = p.parse_args()
    steps, m = load(a.run)
    st, ph = step_table(steps, m)
    kt, cat = kernels(a.run)
    print("## Throughput and MFU\n\n" + throughput(steps, m))
    print("\n## Step time by phase (CUDA events)\n\n" + st)
    print("\n## Memory\n\n" + memory(steps, m))
    print("\n## GPU (nvidia-smi)\n\n"
          + gpu_table(a.run, a.png / "profile_gpu.png" if a.png else None))
    print("\n## Kernels (torch.profiler window)\n\n" + kt)
    if a.png:
        hbar({k: v / 1000 for k, v in ph.items() if v > 0}, "{:.2f} s",
             "Mean micro-batch time by phase (s)",
             a.png / "profile_phases.png")
        hbar({k: 100 * v for k, v in sorted(cat.items(),
                                            key=lambda x: -x[1])},
             "{:.1f}%", "GPU kernel time by class (%)",
             a.png / "profile_kernels.png")


if __name__ == "__main__":
    main()
