"""Expert transcripts -> one training file (T12). Standard library
only, so it runs on the laptop that ran the expert:

    python t12/build_sft.py runs/t12_expert_v2 --min-score 0.5 \\
      -o runs/t12_expert_v2/sft.jsonl

Keeps the latest episode per (variant, seed) with score >=
--min-score (a teacher that let the chiller trip is not worth
copying), and writes one JSON line per episode:

    {"messages": [...the tool loop's conversation...],
     "tools": [...the gym's tool schemas...],
     "meta": {"variant", "seed", "score"}}

The messages are exactly what agent.drive() kept: system, user,
then assistant turns with tool_calls and the tool results with
their budget lines. t12/train_lora.py renders them with Qwen3's
chat template and trains on the assistant turns only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run: Path, min_score: float) -> list[dict]:
    latest: dict[tuple, dict] = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        latest[(e.get("variant"), e.get("seed"))] = e
    tools = json.loads((run / "tools.json").read_text())
    out = []
    for e in latest.values():
        if e.get("score") is None or e["score"] < min_score:
            continue
        t = run / "transcripts" / f"{e['episode_id']}.json"
        if not t.exists():
            continue
        msgs = [clean(m) for m in json.loads(t.read_text())]
        out.append({"messages": msgs, "tools": tools,
                    "meta": {"variant": e["variant"],
                             "seed": e["seed"], "score": e["score"]}})
    return out


def clean(m: dict) -> dict:
    """The fields a chat template reads, and the train mark."""
    keep = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        keep["tool_calls"] = [{"id": c["id"], "type": "function",
                               "function": c["function"]}
                              for c in m["tool_calls"]]
    if m.get("tool_call_id"):
        keep["tool_call_id"] = m["tool_call_id"]
    if m.get("train"):  # correct_agent.py: an expert's turn
        keep["train"] = True
    return keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("-o", "--out", type=Path, required=True)
    a = p.parse_args()
    rows = [r for run in a.runs for r in load(run, a.min_score)]
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    chars = [sum(len(json.dumps(m)) for m in r["messages"]) for r in rows]
    by: dict[str, int] = {}
    for r in rows:
        k = r["meta"]["variant"].split(".")[0]
        by[k] = by.get(k, 0) + 1
    print(json.dumps({"episodes": len(rows), "per_scenario": by,
                      "chars_mean": sum(chars) // max(1, len(chars)),
                      "chars_max": max(chars, default=0),
                      "out": str(a.out)}, indent=2))


if __name__ == "__main__":
    main()
