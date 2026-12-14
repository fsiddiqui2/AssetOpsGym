"""T9's results table: agents x scenarios, mean score and 95% CI.

    uv run python -m assetopsgym.eval_table runs/*/episodes.jsonl
    uv run python -m assetopsgym.eval_table runs/t9/episodes.jsonl \\
      --csv runs/t9/table.csv

Reads the episodes.jsonl lines the agents write (AOG_PROFILE_DIR)
and prints two markdown tables:

1. score by scenario: one row per agent (label and model), one
   column per variant, each cell the mean over seeds +- the 95%
   t-interval. The do-nothing, threshold-rule and oracle policies
   are scored on the same variants and seeds on the pure
   simulator and added as reference rows (ref:...).
2. how each agent ran: episodes, mean score, days of the 60 it
   drove itself before its loop stopped (finish() simulates the
   rest without it), why its loop stopped, failures prevented,
   prompt tokens and LLM seconds per episode.

A rerun of the same agent, variant and seed replaces the earlier
line (logged on stderr).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, stdev

from assetopsgym.server.scenarios import (VARIANTS, do_nothing,
                                          oracle, run, score,
                                          threshold_on_delay)

# two-sided 95% t quantiles by degrees of freedom; 1.96 past 30
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
       2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
       2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
       2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
REFERENCES = {"ref:do_nothing": do_nothing,
              "ref:threshold": threshold_on_delay,
              "ref:oracle": oracle}


@dataclass(frozen=True, slots=True)
class Episode:
    agent: str  # label, with the model when several are mixed
    variant: str
    seed: int
    score: float
    stopped: str | None  # None: the episode ended by itself
    days: float | None  # simulated days the agent drove itself
    failure_prevented: bool | None
    prompt_tokens: int | None
    llm_s: float | None


@dataclass(frozen=True, slots=True)
class Cell:
    n: int
    mean: float
    ci: float | None  # half-width; None for one episode


def episode(line: dict, model: bool) -> Episode:
    """One episodes.jsonl line; `model` appends the model to the
    agent's label."""
    derived = line["profile"]["derived"]
    hours = derived.get("sim_hours")
    agent = line["agent"]
    if model:
        agent = f"{agent} ({line['model']})"
    return Episode(
        agent=agent, variant=line["variant"], seed=line["seed"],
        score=line["score"], stopped=line.get("stopped"),
        days=None if hours is None else hours / 24,
        failure_prevented=line.get("failure_prevented"),
        prompt_tokens=line["tokens"]["prompt"],
        llm_s=line["seconds"]["llm"])


def load(paths: list[Path]) -> list[Episode]:
    """Every scored episode in the files; the last of a rerun."""
    lines = [json.loads(l) for p in paths
             for l in p.read_text().splitlines() if l.strip()]
    lines = [l for l in lines if l.get("score") is not None]
    several = len({l["model"] for l in lines}) > 1
    seen: dict[tuple, Episode] = {}
    for l in lines:
        e = episode(l, several)
        key = (e.agent, e.variant, e.seed)
        if key in seen:
            print(f"rerun replaces earlier: {key}", file=sys.stderr)
        seen[key] = e
    return list(seen.values())


def references(pairs: set[tuple[str, int]]) -> list[Episode]:
    """The scripted reference policies on these variant-seed
    pairs, on the pure simulator."""
    out = []
    for name, policy in REFERENCES.items():
        for vid, seed in sorted(pairs):
            v = replace(VARIANTS[vid], seed=seed)
            r = run(v, policy)
            out.append(Episode(
                agent=name, variant=vid, seed=seed,
                score=score(v, r).score, stopped=None, days=60.0,
                failure_prevented=r.failure_prevented,
                prompt_tokens=None, llm_s=None))
    return out


def cell(xs: list[float]) -> Cell:
    n = len(xs)
    if n < 2:
        return Cell(n, mean(xs), None)
    t = T95[n - 2] if n - 2 < len(T95) else 1.96
    return Cell(n, mean(xs), t * stdev(xs) / math.sqrt(n))


def fmt(c: Cell | None) -> str:
    if c is None:
        return ""
    if c.ci is None:
        return f"{c.mean:.2f}"
    return f"{c.mean:.2f} ± {c.ci:.2f}"


def grid(eps: list[Episode]
         ) -> tuple[list[str], list[str], dict]:
    """Agents, variants and (agent, variant) -> Cell; the
    variant "all" pools every episode of the agent."""
    by: dict[tuple[str, str], list[float]] = defaultdict(list)
    for e in eps:
        by[(e.agent, e.variant)].append(e.score)
        by[(e.agent, "all")].append(e.score)
    agents = sorted({e.agent for e in eps},
                    key=lambda a: (a.startswith("ref:"), a))
    variants = sorted({e.variant for e in eps})
    return agents, variants, {k: cell(v) for k, v in by.items()}


def score_table(eps: list[Episode]) -> str:
    agents, variants, cells = grid(eps)
    cols = [*variants, "all"]
    heads = [c.removesuffix(".base") for c in cols]
    rows = ["| agent | " + " | ".join(heads) + " |",
            "|---" * (len(cols) + 1) + "|"]
    for a in agents:
        rows.append(f"| {a} | " + " | ".join(
            fmt(cells.get((a, v))) for v in cols) + " |")
    return "\n".join(rows)


def _avg(xs: list) -> str:
    xs = [x for x in xs if x is not None]
    return f"{mean(xs):,.0f}" if xs else ""


def run_table(eps: list[Episode]) -> str:
    rows = ["| agent | episodes | days driven | stopped by |"
            " failures prevented | prompt tokens / ep |"
            " LLM s / ep |",
            "|---|---|---|---|---|---|---|"]
    for a in sorted({e.agent for e in eps}):
        mine = [e for e in eps if e.agent == a]
        days = [e.days for e in mine if e.days is not None]
        stops = Counter(e.stopped or "itself" for e in mine)
        faults = [e.failure_prevented for e in mine
                  if e.failure_prevented is not None]
        cols = [
            a, str(len(mine)),
            f"{mean(days):.1f}" if days else "",
            ", ".join(f"{k} {n}" for k, n in stops.items()),
            f"{sum(faults)}/{len(faults)}" if faults else "",
            _avg([e.prompt_tokens for e in mine]),
            _avg([e.llm_s for e in mine])]
        rows.append("| " + " | ".join(cols) + " |")
    return "\n".join(rows)


def write_csv(path: Path, eps: list[Episode]) -> None:
    agents, variants, cells = grid(eps)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "variant", "n", "mean", "ci95"])
        for a in agents:
            for v in [*variants, "all"]:
                c = cells.get((a, v))
                if c is not None:
                    w.writerow([a, v, c.n, round(c.mean, 4),
                                "" if c.ci is None
                                else round(c.ci, 4)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--no-references", action="store_true")
    a = p.parse_args()
    eps = load(a.episodes)
    if not eps:
        sys.exit("no scored episodes")
    agent_eps = eps
    if not a.no_references:
        eps = eps + references({(e.variant, e.seed)
                                for e in eps})
    print("## Score by scenario (mean ± 95% CI over seeds)\n")
    print(score_table(eps))
    print("\n## How the agents ran\n")
    print(run_table(agent_eps))
    if a.csv:
        write_csv(a.csv, eps)


if __name__ == "__main__":
    main()
