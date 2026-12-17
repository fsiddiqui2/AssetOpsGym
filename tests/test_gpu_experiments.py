"""Unit tests for the extended GPU experiment suite:
- t12/build_sft.py Best-of-K RFT selection & scenario filtering
- t12/train_lora.py & keep_think.py multi-turn template parity
- infra/hf_serve.py OpenAI tool-call server & Prometheus /metrics
- infra/study_table.py batch aggregation & paired episode audit
- agent.py / search_agent.py tools.json export for RFT
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build_sft = _load_module("build_sft", "t12/build_sft.py")
keep_think = _load_module("keep_think", "t12/keep_think.py")
hf_serve = _load_module("hf_serve", "infra/hf_serve.py")
study_table = _load_module("study_table", "infra/study_table.py")


class FakeQwen3Tokenizer:
    """Mimics Qwen3's exact Jinja condition on empty think blocks."""

    eos_token_id = 2
    chat_template = (
        "header "
        "loop.last or (not loop.last and reasoning_content) "
        "footer"
    )

    def apply_chat_template(self, messages, tools=None,
                            tokenize=False,
                            add_generation_prompt=False,
                            enable_thinking=True,
                            chat_template=None):
        tpl = chat_template or self.chat_template
        keep_all = "loop.last" not in tpl
        parts: list[str] = []
        last_idx = len(messages) - 1
        for i, m in enumerate(messages):
            role = m["role"]
            parts.append(f"<|im_start|>{role}\n")
            if role == "assistant" and not enable_thinking:
                if keep_all or i == last_idx:
                    parts.append("<think>\n\n</think>\n\n")
            if m.get("content"):
                parts.append(m["content"])
            for j, tc in enumerate(m.get("tool_calls") or []):
                if (j == 0 and m.get("content")) or j > 0:
                    parts.append("\n")
                fn = tc["function"]
                args = fn["arguments"]
                s_args = (args if isinstance(args, str)
                          else json.dumps(args))
                body = json.dumps({"name": fn["name"],
                                   "arguments": json.loads(s_args)})
                parts.append(f"<tool_call>\n{body}\n</tool_call>")
            parts.append("<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if not enable_thinking:
                parts.append("<think>\n\n</think>\n\n")
        text = "".join(parts)
        return self(text)["input_ids"] if tokenize else text

    def __call__(self, text: str, return_offsets_mapping=False,
                 add_special_tokens=False, return_tensors=None):
        ids = [ord(c) for c in text]
        out: dict = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1)
                                     for i in range(len(text))]
        if return_tensors == "pt":
            return NS(input_ids=FakeIds(ids))
        return out

    def decode(self, ids, skip_special_tokens=False):
        vals = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(chr(x) for x in vals)


class FakeIds:
    def __init__(self, row: list[int]):
        self.row = list(row)
        self.shape = (1, len(self.row))

    def to(self, _device):
        return self

    def __getitem__(self, idx):
        return self.row if idx == 0 else self.row[idx]


def _sample_episode() -> dict:
    return {
        "tools": [{"type": "function",
                   "function": {"name": "advance_time"}}],
        "meta": {"variant": "cf_fast.base", "seed": 1000,
                 "score": 1.0},
        "messages": [
            {"role": "system", "content": "Run chiller."},
            {"role": "user", "content": "Start."},
            {"role": "assistant", "content": "Day 0 check.",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {
                                 "name": "advance_time",
                                 "arguments": '{"hours": 72}'}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": '{"sim_hours_advanced": 72}'},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c2", "type": "function",
                             "function": {
                                 "name": "advance_time",
                                 "arguments": '{"hours": 72}'}}]},
        ],
    }


def test_keep_think_fixes_multiturn_prefix_parity():
    train_lora = _load_module("train_lora", "t12/train_lora.py")
    tok = FakeQwen3Tokenizer()
    ex = _sample_episode()

    # Without template patching, turn 2 prompt drops turn 1's think
    unpatched = train_lora.prompt_at(tok, ex, 4, thinking=False)
    raw_turn2 = tok.apply_chat_template(
        ex["messages"][:4], add_generation_prompt=True,
        enable_thinking=False)
    assert unpatched != raw_turn2

    # With keep_think (thinking=False), every turn matches char+tok
    assert train_lora.check_prefixes(tok, ex, thinking=False) == 2
    assert train_lora.check_prefixes(tok, ex, thinking=True) == 2

    enc = train_lora.encode(tok, ex, thinking=False)
    # Prompt + prefilled <think></think> before turn 1 is masked
    s0, s1 = enc["spans"][0]
    assert all(x == -100 for x in enc["labels"][:s0])
    assert all(x != -100 for x in enc["labels"][s0:s1])


def test_train_lora_checkpoint_state_and_resume_slice(tmp_path):
    train_lora = _load_module("train_lora", "t12/train_lora.py")
    assert train_lora.read_state(tmp_path) is None
    train_lora.write_state(tmp_path, step=20, steps=41,
                           thinking=False)
    st = train_lora.read_state(tmp_path)
    assert st == {"step": 20, "steps": 41, "thinking": False}
    order = list(range(32))
    assert train_lora.resume_slice(order, start_step=2, accum=8) == (
        list(range(16, 32)))


def test_build_sft_picks_best_of_k_and_filters_scenarios(tmp_path):
    tools = [{"type": "function", "function": {"name": "finish"}}]
    for k, (s_cw, s_cf) in enumerate([(0.30, 1.00), (0.95, 0.80)]):
        d = tmp_path / f"k{k}"
        (d / "transcripts").mkdir(parents=True)
        if k == 0:
            (d / "tools.json").write_text(json.dumps(tools))
        rows = [
            {"episode_id": f"cw_{k}", "variant": "cw_parts_wait.base",
             "seed": 1000, "score": s_cw},
            {"episode_id": f"cf_{k}", "variant": "cf_fast.base",
             "seed": 1000, "score": s_cf},
        ]
        (d / "episodes.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows))
        for r in rows:
            (d / "transcripts" / f"{r['episode_id']}.json").write_text(
                json.dumps([{"role": "assistant",
                             "content": r["episode_id"]}]))

    all_rows = build_sft.load_runs(
        [tmp_path / "k0", tmp_path / "k1"], min_score=0.5)
    by_var = {r["meta"]["variant"]: r for r in all_rows}
    assert by_var["cw_parts_wait.base"]["meta"]["score"] == 0.95
    assert (by_var["cw_parts_wait.base"]["messages"][0]["content"]
            == "cw_1")
    assert by_var["cf_fast.base"]["meta"]["score"] == 1.00

    weak = build_sft.load_runs(
        [tmp_path / "k0", tmp_path / "k1"], min_score=0.5,
        scenarios={"cw_parts_wait"})
    assert [r["meta"]["variant"] for r in weak] == [
        "cw_parts_wait.base"]


def test_hf_serve_normalize_and_hermes_parser():
    msgs = [{"role": "assistant", "content": None,
             "tool_calls": [{"id": "c1", "function": {
                 "name": "advance_time",
                 "arguments": '{"hours": 24}'}}]}]
    norm = hf_serve.normalize_messages(msgs)
    assert norm[0]["tool_calls"][0]["function"]["arguments"] == {
        "hours": 24}

    raw = (
        "<think>\n\n</think>\n\nChecking drift.\n"
        '<tool_call>\n{"name": "advance_time", '
        '"arguments": {"hours": 72}}\n</tool_call><|im_end|>'
    )
    parsed = hf_serve.parse_hermes_reply(raw)
    assert parsed.finish_reason == "tool_calls"
    assert parsed.content == "Checking drift."
    assert len(parsed.tool_calls) == 1
    fn = parsed.tool_calls[0]["function"]
    assert fn["name"] == "advance_time"
    assert json.loads(fn["arguments"]) == {"hours": 72}

    plain = hf_serve.parse_hermes_reply("All done.<|im_end|>")
    assert plain.finish_reason == "stop"
    assert plain.content == "All done."
    assert plain.tool_calls == []


def test_hf_serve_app_completions_context_guard_and_metrics():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from assetopsgym.profiling import vllm_work

    reply = ('<tool_call>{"name": "finish", '
             '"arguments": {}}</tool_call><|im_end|>')

    class FakeModel:
        device = "cpu"

        def __init__(self):
            self._pre = []
            self._post = []

        def register_forward_pre_hook(self, fn):
            self._pre.append(fn)
            return NS(remove=lambda: self._pre.remove(fn))

        def register_forward_hook(self, fn):
            self._post.append(fn)
            return NS(remove=lambda: self._post.remove(fn))

        def step(self):
            for fn in list(self._pre):
                fn(self, ())
            for fn in list(self._post):
                fn(self, (), None)

        def generate(self, ids, **kwargs):
            # Trigger 1 prefill forward + 2 decode forwards for hooks
            self.step()
            self.step()
            self.step()
            return [ids.row + [ord(c) for c in reply]]

    tok = FakeQwen3Tokenizer()
    app = hf_serve.build_app(
        FakeModel(), tok, "Qwen/Qwen3-8B", max_model_len=200,
        enable_thinking=False, api_key="secret")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    hdr = {"Authorization": "Bearer secret"}
    assert client.get("/v1/models", headers=hdr).status_code == 200

    m0 = _scrape_text(client.get("/metrics", headers=hdr).text)
    r = client.post("/v1/chat/completions", headers=hdr, json={
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == (
        "finish")

    m1 = _scrape_text(client.get("/metrics", headers=hdr).text)
    work = vllm_work(m0, m1)
    assert work.requests == 1
    assert work.cached_prompt_tokens == 0
    assert work.generation_tokens == len(reply)

    # Context overflow returns 400 mentioning "context length"
    big = client.post("/v1/chat/completions", headers=hdr, json={
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": "x" * 250}],
    })
    assert big.status_code == 400
    assert "context length" in big.json()["error"]["message"]


def _scrape_text(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        k, v = line.rsplit(" ", 1)
        out[k] = float(v)
    return out


def test_study_table_summary_and_paired_audit(tmp_path):
    for cfg, rgpuh, score, stop in [("a", 100.0, -0.05, "turn limit"),
                                    ("b", 200.0, -0.15, "no tool")]:
        d = tmp_path / cfg / "envs8-rep1"
        d.mkdir(parents=True)
        (d / "batch.json").write_text(json.dumps({
            "episodes": 2, "wall_s": 10.0,
            "rollouts_per_gpu_hour": rgpuh, "mean_score": score,
            "completion_tokens": 500,
            "gpu": {"available": True, "util_mean": 95.0},
            "vllm": {"requests": 10, "prompt_tokens": 1000,
                     "cached_prompt_tokens": 950, "queue_s": 0.0,
                     "prefill_s": 1.0, "decode_s": 8.0},
        }))
        eps = [
            {"variant": f"v{i}", "seed": 1000, "score": score - 0.01 * i,
             "stopped": stop, "tool_calls": 40,
             "tokens": {"prompt": 500, "completion": 250},
             "result": {"event_terms": {"missed_failures": 1.0,
                                        "false_dispatches": 0.0}}}
            for i in range(2)
        ]
        (d / "episodes.jsonl").write_text(
            "\n".join(json.dumps(e) for e in eps))

    rows = study_table.summarize_points(tmp_path)
    assert [r.rgpuh_mean for r in rows] == [100.0, 200.0]
    audit = study_table.paired_audit(tmp_path, "a", "b", [8])
    assert audit.pairs == 2
    assert round(audit.diff_mean, 4) == -0.1


def test_agent_saves_tools_json_when_profile_dir_is_set(
        tmp_path, monkeypatch):
    pytest.importorskip("openai")
    from assetopsgym import agent as A
    from test_agent import Env, Model

    monkeypatch.setenv("AOG_PROFILE_DIR", str(tmp_path))
    A.run_episode(Env(), Model(99, RuntimeError()), "m", None, 2)
    tools = json.loads((tmp_path / "tools.json").read_text())
    assert tools[0]["function"]["name"] == "advance_time"


def test_paired_audit_counts_cells_not_repetitions(tmp_path):
    def ep(score: float) -> dict:
        return {"variant": "v0", "seed": 1000, "score": score,
                "stopped": None, "tool_calls": 1,
                "tokens": {"prompt": 1, "completion": 1},
                "result": {"event_terms": {}}}
    for cfg, scores in [("a", (0.0, 0.2)), ("b", (0.5, 0.5))]:
        for rep, score in enumerate(scores, 1):
            d = tmp_path / cfg / f"envs8-rep{rep}"
            d.mkdir(parents=True)
            (d / "episodes.jsonl").write_text(json.dumps(ep(score)))
    audit = study_table.paired_audit(tmp_path, "a", "b", [8])
    assert audit.pairs == 1  # two repetitions of one cell
    assert round(audit.diff_mean, 4) == 0.4
    assert round(audit.rep_sd_a, 4) == 0.1414
    assert audit.rep_sd_b == 0.0


def test_kernel_table_buckets_and_shares():
    kt = _load_module("kernel_table", "infra/kernel_table.py")
    events = [
        {"cat": "kernel", "name": "ampere_sgemm_128x64", "ts": 0,
         "dur": 600},
        {"cat": "kernel", "name": "flash_fwd_kernel", "ts": 600,
         "dur": 300},
        {"cat": "gpu_memcpy", "name": "Memcpy HtoD", "ts": 1000,
         "dur": 100},
        {"cat": "cpu_op", "name": "aten::linear", "ts": 0,
         "dur": 5000},
    ]
    row = kt.fold("t", events, top_n=1)
    assert row.shares == {"attention": 0.3, "copy": 0.1,
                          "gemm": 0.6}
    assert row.gpu_s == 0.001 and row.span_s == 0.0011
    assert row.top[0].name == "ampere_sgemm_128x64"
    with pytest.raises(ValueError):
        kt.fold("cpu", events[3:], top_n=1)


def test_sweep_refuses_fewer_episodes_than_streams():
    import subprocess
    r = subprocess.run(
        ["bash", "infra/sweep.sh", "curve"], text=True,
        capture_output=True, cwd=Path(__file__).parent.parent,
        env={"PATH": "/usr/bin:/bin", "LEVELS": "24",
             "EPS_BATCH": "20", "OUT": "/nonexistent"})
    assert r.returncode == 1
    assert "raise EPS_BATCH" in r.stdout
