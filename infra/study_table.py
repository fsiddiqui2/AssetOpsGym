"""Aggregate serving study batches and run paired episode audits.

    uv run python infra/study_table.py outputs/final
    uv run python infra/study_table.py outputs/final \\
      --pair default fp8 --levels 8 12 16
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PointRow:
    cfg: str
    envs: int
    reps: int
    episodes: int
    rgpuh_mean: float
    rgpuh_sd: float
    rgpuh_min: float
    rgpuh_max: float
    tok_s_mean: float
    tok_s_sd: float
    cache_min: float
    cache_max: float
    queue_s: float
    prefill_s: float
    decode_s: float
    gpu_util: float | None
    score_mean: float
    score_sd: float


@dataclass(frozen=True, slots=True)
class PairedAudit:
    cfg_a: str
    cfg_b: str
    levels: tuple[int, ...]
    pairs: int  # distinct (streams, variant, seed) cells
    identical: int
    # mean sd of a cell's score over its repetitions: the noise
    # a difference between the arms has to clear
    rep_sd_a: float
    rep_sd_b: float
    mean_a: float
    mean_b: float
    diff_mean: float
    t_stat: float
    turns_a: float
    turns_b: float
    comp_tok_a: float
    comp_tok_b: float
    stops_a: dict[str, int]
    stops_b: dict[str, int]
    terms_a: dict[str, float]
    terms_b: dict[str, float]


def _stat(xs: list[float]) -> tuple[float, float, float, float]:
    if not xs:
        return 0.0, 0.0, 0.0, 0.0
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return statistics.mean(xs), sd, min(xs), max(xs)


def summarize_points(root: Path) -> list[PointRow]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for bf in sorted(root.glob("*/envs*/batch.json")):
        cfg = bf.parent.parent.name
        if cfg == "smoke":
            continue
        m = re.match(r"envs(\d+)-rep(\d+)", bf.parent.name)
        if not m:
            continue
        grouped[(cfg, int(m.group(1)))].append(
            json.loads(bf.read_text()))
    rows: list[PointRow] = []
    for (cfg, n), ds in sorted(grouped.items()):
        rm, rsd, rmin, rmax = _stat(
            [d["rollouts_per_gpu_hour"] for d in ds])
        tm, tsd, _, _ = _stat(
            [d["completion_tokens"] / d["wall_s"] for d in ds])
        caches = [
            100.0 * d["vllm"]["cached_prompt_tokens"]
            / max(1, d["vllm"]["prompt_tokens"])
            for d in ds if d.get("vllm")]
        _, _, cmin, cmax = _stat(caches)
        qs = [d["vllm"]["queue_s"] / max(1, d["vllm"]["requests"])
              for d in ds if d.get("vllm")]
        ps = [d["vllm"]["prefill_s"] / max(1, d["vllm"]["requests"])
              for d in ds if d.get("vllm")]
        decs = [d["vllm"]["decode_s"] / max(1, d["vllm"]["requests"])
                for d in ds if d.get("vllm")]
        utils = [d["gpu"]["util_mean"] for d in ds
                 if d.get("gpu", {}).get("available")]
        sm, ssd, _, _ = _stat([d["mean_score"] for d in ds])
        rows.append(PointRow(
            cfg=cfg, envs=n, reps=len(ds),
            episodes=sum(d["episodes"] for d in ds),
            rgpuh_mean=rm, rgpuh_sd=rsd,
            rgpuh_min=rmin, rgpuh_max=rmax,
            tok_s_mean=tm, tok_s_sd=tsd,
            cache_min=cmin, cache_max=cmax,
            queue_s=statistics.mean(qs) if qs else 0.0,
            prefill_s=statistics.mean(ps) if ps else 0.0,
            decode_s=statistics.mean(decs) if decs else 0.0,
            gpu_util=statistics.mean(utils) if utils else None,
            score_mean=sm, score_sd=ssd))
    return rows


def _load_arm(root: Path, cfg: str,
              levels: list[int]) -> dict[tuple, list[dict]]:
    """Episodes by (streams, variant, seed). A sweep's
    repetitions rerun the same cells, so they are one cell's
    list, not more pairs."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for n in levels:
        for ef in sorted(
                (root / cfg).glob(f"envs{n}-rep*/episodes.jsonl")):
            m = re.match(r"envs(\d+)-rep(\d+)", ef.parent.name)
            if not m:
                continue
            for line in ef.read_text().splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                out[(n, e["variant"], e["seed"])].append(e)
    return out


def _cell_scores(arm: dict[tuple, list[dict]],
                 keys: list[tuple]) -> list[float]:
    return [statistics.mean(e["score"] for e in arm[k])
            for k in keys]


def _rep_sd(arm: dict[tuple, list[dict]],
            keys: list[tuple]) -> float:
    sds = [statistics.stdev(e["score"] for e in arm[k])
           for k in keys if len(arm[k]) > 1]
    return statistics.mean(sds) if sds else 0.0


def paired_audit(root: Path, cfg_a: str, cfg_b: str,
                 levels: list[int]) -> PairedAudit:
    arm_a = _load_arm(root, cfg_a, levels)
    arm_b = _load_arm(root, cfg_b, levels)
    keys = sorted(set(arm_a) & set(arm_b))
    if not keys:
        raise ValueError(
            f"no matched episodes for {cfg_a} vs {cfg_b} at {levels}")
    ea = [e for k in keys for e in arm_a[k]]
    eb = [e for k in keys for e in arm_b[k]]
    diffs = [b - a for a, b in zip(_cell_scores(arm_a, keys),
                                   _cell_scores(arm_b, keys))]
    dm = statistics.mean(diffs)
    dsd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = dsd / math.sqrt(len(diffs)) if dsd > 0 else 0.0

    def fold_terms(eps: list[dict]) -> dict[str, float]:
        acc: dict[str, list[float]] = defaultdict(list)
        for e in eps:
            for k, v in e["result"]["event_terms"].items():
                acc[k].append(float(v))
        return {k: round(statistics.mean(v), 4)
                for k, v in acc.items()}

    return PairedAudit(
        cfg_a=cfg_a, cfg_b=cfg_b, levels=tuple(levels),
        pairs=len(keys),
        identical=sum(1 for x in diffs if abs(x) < 1e-4),
        rep_sd_a=_rep_sd(arm_a, keys),
        rep_sd_b=_rep_sd(arm_b, keys),
        mean_a=statistics.mean(e["score"] for e in ea),
        mean_b=statistics.mean(e["score"] for e in eb),
        diff_mean=dm,
        t_stat=dm / se if se > 0 else 0.0,
        turns_a=statistics.mean(e["tool_calls"] for e in ea),
        turns_b=statistics.mean(e["tool_calls"] for e in eb),
        comp_tok_a=statistics.mean(
            e["tokens"]["completion"] for e in ea),
        comp_tok_b=statistics.mean(
            e["tokens"]["completion"] for e in eb),
        stops_a=dict(Counter(str(e["stopped"]) for e in ea)),
        stops_b=dict(Counter(str(e["stopped"]) for e in eb)),
        terms_a=fold_terms(ea), terms_b=fold_terms(eb))


def print_table(rows: list[PointRow]) -> None:
    hdr = ("cfg             N reps eps | r/gpuh (mean±sd [min,max]) "
           "| gen_tok/s    | cache%     | q_s  pref_s dec_s | util% "
           "| score")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        u = f"{r.gpu_util:5.1f}" if r.gpu_util is not None else "  n/a"
        print(
            f"{r.cfg:<14} {r.envs:2d} {r.reps:4d} {r.episodes:3d} | "
            f"{r.rgpuh_mean:6.1f}±{r.rgpuh_sd:4.1f} "
            f"[{r.rgpuh_min:5.1f},{r.rgpuh_max:5.1f}] | "
            f"{r.tok_s_mean:6.1f}±{r.tok_s_sd:4.1f} | "
            f"{r.cache_min:4.1f}-{r.cache_max:4.1f}% | "
            f"{r.queue_s:4.2f} {r.prefill_s:6.3f} {r.decode_s:5.3f} | "
            f"{u} | {r.score_mean:+.3f}±{r.score_sd:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path,
                   default=Path("outputs/final"))
    p.add_argument("--pair", nargs=2, metavar=("CFG_A", "CFG_B"),
                   default=None)
    p.add_argument("--levels", nargs="*", type=int,
                   default=[8, 12, 16])
    a = p.parse_args()
    rows = summarize_points(a.root)
    print_table(rows)
    if a.pair:
        audit = paired_audit(a.root, a.pair[0], a.pair[1], a.levels)
        print("\nPaired episode audit:")
        print(json.dumps({
            "pair": f"{audit.cfg_b} - {audit.cfg_a}",
            "levels": audit.levels, "pairs": audit.pairs,
            "identical": audit.identical,
            "rep_sd": [round(audit.rep_sd_a, 4),
                       round(audit.rep_sd_b, 4)],
            "score_a": round(audit.mean_a, 4),
            "score_b": round(audit.mean_b, 4),
            "diff": round(audit.diff_mean, 4),
            "t_stat": round(audit.t_stat, 2),
            "turns": [round(audit.turns_a, 1),
                      round(audit.turns_b, 1)],
            "completion_tok": [round(audit.comp_tok_a, 1),
                               round(audit.comp_tok_b, 1)],
            "stops_a": audit.stops_a, "stops_b": audit.stops_b,
            "terms_a": audit.terms_a, "terms_b": audit.terms_b},
            indent=2))


if __name__ == "__main__":
    main()
