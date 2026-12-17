"""Expert or RFT transcripts -> one training file (T12).
Standard library only, so it runs on the laptop that ran the gym:

    python t12/build_sft.py runs/t12_expert_v2 --min-score 0.5 \\
      -o runs/t12_expert_v2/sft.jsonl

Keeps the best-scoring episode per (variant, seed) across all
input run directories (ties go to the latest run) with score >=
--min-score, optionally filtered to --scenarios, and writes one
JSON line per episode:

    {"messages": [...the tool loop's conversation...],
     "tools": [...the gym's tool schemas...],
     "meta": {"variant", "seed", "score"}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_runs(runs: list[Path], min_score: float,
              scenarios: set[str] | None = None) -> list[dict]:
    best: dict[tuple, tuple[Path, dict]] = {}
    tools = None
    for run in runs:
        tf = run / "tools.json"
        if tools is None and tf.exists():
            tools = json.loads(tf.read_text())
        ef = run / "episodes.jsonl"
        if not ef.exists():
            continue
        for line in ef.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            s = e.get("score")
            v = e.get("variant") or ""
            if s is None or s < min_score:
                continue
            if scenarios and v.split(".")[0] not in scenarios:
                continue
            key = (v, e.get("seed"))
            prev = best.get(key)
            if prev is None or s >= prev[1]["score"]:
                best[key] = (run, e)
    if tools is None:
        raise FileNotFoundError("no tools.json in input runs")
    out = []
    for run, e in best.values():
        t = run / "transcripts" / f"{e['episode_id']}.json"
        if not t.exists():
            continue
        msgs = [clean(m) for m in json.loads(t.read_text())]
        out.append({"messages": msgs, "tools": tools,
                    "meta": {"variant": e["variant"],
                             "seed": e["seed"],
                             "score": e["score"]}})
    return out


def load(run: Path, min_score: float) -> list[dict]:
    return load_runs([run], min_score)


def clean(m: dict) -> dict:
    """Only the fields a chat template reads."""
    keep = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        keep["tool_calls"] = [{"id": c["id"], "type": "function",
                               "function": c["function"]}
                              for c in m["tool_calls"]]
    if m.get("tool_call_id"):
        keep["tool_call_id"] = m["tool_call_id"]
    return keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--scenarios", nargs="*", default=None,
                   help="keep only these scenario prefixes")
    p.add_argument("-o", "--out", type=Path, required=True)
    a = p.parse_args()
    scen = set(a.scenarios) if a.scenarios else None
    rows = load_runs(a.runs, a.min_score, scen)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    chars = [sum(len(json.dumps(m)) for m in r["messages"])
             for r in rows]
    by: dict[str, int] = {}
    for r in rows:
        k = r["meta"]["variant"].split(".")[0]
        by[k] = by.get(k, 0) + 1
    print(json.dumps({
        "episodes": len(rows), "per_scenario": by,
        "chars_mean": sum(chars) // max(1, len(chars)),
        "chars_max": max(chars, default=0),
        "out": str(a.out)}, indent=2))


if __name__ == "__main__":
    main()
