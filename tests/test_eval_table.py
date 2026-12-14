"""The T9 table: CIs, reruns, reference rows (pure, no CouchDB)."""

import json

from assetopsgym.eval_table import (cell, load, references,
                                    score_table)


def line(agent, variant, seed, score, model="m"):
    return {"agent": agent, "model": model, "variant": variant,
            "seed": seed, "score": score, "stopped": "turn limit",
            "failure_prevented": False,
            "tokens": {"prompt": 10, "completion": 1},
            "seconds": {"llm": 1.0, "env": 0.1},
            "profile": {"derived": {"sim_hours": 240.0}}}


def test_cell_is_mean_and_t_interval():
    c = cell([0.0, 1.0, 2.0])
    assert c.n == 3 and c.mean == 1.0
    assert abs(c.ci - 4.303 / 3 ** 0.5) < 1e-9  # sd 1, df 2
    assert cell([0.5]).ci is None


def test_rerun_replaces_and_unscored_is_dropped(tmp_path):
    p = tmp_path / "episodes.jsonl"
    rows = [line("a", "v", 1, 0.1), line("a", "v", 1, 0.9),
            line("a", "v", 2, None)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    eps = load([p])
    assert [(e.seed, e.score, e.days) for e in eps] == [
        (1, 0.9, 10.0)]


def test_two_models_are_two_rows(tmp_path):
    p = tmp_path / "episodes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        line("a", "v", 1, 0.1, "x"), line("a", "v", 1, 0.2, "y")]))
    assert {e.agent for e in load([p])} == {"a (x)", "a (y)"}


def test_oracle_reference_scores_one_on_a_suite_base():
    refs = references({("cf_fast.base", 2000)})
    oracle = [e for e in refs if e.agent == "ref:oracle"]
    assert oracle[0].score == 1.0
    table = score_table(refs)
    assert "| cf_fast |" in table.splitlines()[0]
