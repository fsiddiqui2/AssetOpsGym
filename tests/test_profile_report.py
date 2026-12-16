"""T10's report on hand-made episodes and batch logs (pure)."""

import json

from assetopsgym.profile_report import report


def line(agent, llm, env):
    stage = {"count": 2, "seconds": llm, "p50_ms": 200.0,
             "p95_ms": 900.0}
    return {"agent": agent,
            "profile": {"derived": {
                "wall_s": llm + env, "llm_s": llm, "env_s": env,
                "prompt_tokens": 1000, "completion_tokens": 10,
                "sim_hours": 240.0, "llm_calls": 5,
                "tool_calls": 6, "tokens_per_sim_hour": 4.2,
                "sim_hours_per_wall_s": 2.4},
                "by_name": {"llm.chat": stage}},
            "server_profile": {
                "derived": {"sim_s": 1.0, "couch_s": 2.0,
                            "aob_s": 3.0},
                "by_name": {"mcp.aob": {"count": 1, "seconds": 3.0,
                                        "p50_ms": 3000.0,
                                        "p95_ms": 3000.0}}}}


def test_tables_fold_per_agent(tmp_path):
    (tmp_path / "episodes.jsonl").write_text("\n".join(
        json.dumps(l) for l in [line("a", 90, 10),
                                line("a", 70, 30)]))
    out = report([tmp_path], None)
    assert ("| a | 2 | 100.0 | 80.0 | 20.0 | 1.0 | 2.0 | 3.0 | 80 |"
            in out)
    # 1000 prompt tokens over 5 calls; 240 sim hours = 10 days
    assert "| a | 6.0 | 5.0 | 1,000 | 10 | 200 | 4 | 10.0 | 2.40 |" \
        in out
    # llm.chat pooled: 4 calls, 160 s
    assert "| a | llm.chat | 4 | 40,000 | 200 | 900 | 160 |" in out
    assert "| a | mcp.aob | 2 |" in out


def test_batch_line_and_gpu_window(tmp_path):
    batch = {"agent": "a", "envs": 4, "episodes": 30, "errors": [],
             "started": 1000.0, "wall_s": 600.0,
             "rollouts_per_hour": 180.0,
             "vllm": {"queue_s": 1.0, "prefill_s": 2.0,
                      "decode_s": 7.0, "prompt_tokens": 100,
                      "cached_prompt_tokens": 80,
                      "decode_tokens_per_s": 50.0}}
    (tmp_path / "a.log").write_text(
        "noise\n" + json.dumps(batch, indent=2))
    (tmp_path / "b.log").write_text("still running\n")
    gpu = tmp_path / "gpu.log"
    # epoch, index, util %, MiB used, MiB total; the last is outside
    gpu.write_text("1100, 0, 50, 30720, 40960\n"
                   "1200, 0, 100, 34816, 40960\n"
                   "9999, 0, 0, 1024, 40960\n")
    out = report([tmp_path], gpu)
    assert ("| a | 30 | 0 | 10.0 | 180.00 | 10 | 20 | 70 | 80 | 50 "
            "| 75.0 | 34.0 |") in out
