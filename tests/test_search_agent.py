"""Best-of-K search with a scripted model and a fake gym: only
the picked candidate reaches the environment."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

pytest.importorskip("openai")
from openai import BadRequestError  # noqa: E402

from assetopsgym import search_agent as S  # noqa: E402
from assetopsgym import verifier as V  # noqa: E402
from assetopsgym.server.tools import load_manifest  # noqa: E402

READ = ("sensor_stats", {"sensor": "Evaporator Approach"})
WAIT = ("advance_time", {"hours": 24})
LEAK = ("create_work_order", {"failure_code": "CH-REFRIG"})
FLOW = ("create_work_order", {"failure_code": "CH-COND"})
DONE = ("finish", {})


def message(i: int, step: tuple | None, text: str = ""):
    calls = [] if step is None else [NS(
        id=f"c{i}", function=NS(name=step[0],
                                arguments=json.dumps(step[1])))]
    return NS(tool_calls=calls or None, content=text,
              model_dump=lambda exclude_none: {
                  "role": "assistant",
                  "tool_calls": [c.id for c in calls]})


class Model:
    """`script(turn, temperature, k)` names each sample's step
    (k counts the turn's samples); `verdict` is the judge's
    reply. Every request is kept in `sent`."""

    def __init__(self, script, verdict: str = "1",
                 delay: float = 0.0):
        self.script, self.verdict, self.delay = (script, verdict,
                                                 delay)
        self.sent, self.lock = [], threading.Lock()
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **req):
        time.sleep(self.delay)
        with self.lock:
            # a copy: the agent goes on appending to its list
            self.sent.append({**req,
                              "messages": list(req["messages"])})
            n = len(self.sent)
            judged = req.get("tool_choice") == "none"
            samples = [r for r in self.sent
                       if r.get("tool_choice") is None]
        usage = NS(prompt_tokens=100, completion_tokens=10)
        if judged:
            return NS(choices=[NS(message=message(
                n, None, self.verdict))], usage=usage)
        turn = len({len(r["messages"]) for r in samples}) - 1
        k = sum(1 for r in samples
                if len(r["messages"]) == len(req["messages"])) - 1
        step = self.script(turn, req["temperature"], k)
        return NS(choices=[NS(message=message(n, step))],
                  usage=usage)


class Env:
    def __init__(self):
        self.calls = []

    def reset(self, variant, seed):
        return NS(observation=NS(metadata={
            "instruction": "Keep the chiller running.",
            "episode_id": "ep", "seed": 7,
            "sim_time": "2026-06-01T00:00:00",
            "shift_end": "2026-06-04T00:00:00"}))

    def list_tools(self):
        return [NS(name=n, description="", input_schema=None)
                for n in ("sensor_stats", "advance_time",
                          "create_work_order", "finish")]

    def step(self, action):
        self.calls.append((action.tool_name, action.arguments))
        done = action.tool_name == "finish"
        meta = {"result": {"variant": "fake"}} if done else {}
        return NS(done=done, reward=0.5 if done else 0.0,
                  observation=NS(error=None, metadata=meta,
                                 result={"data": {"ok": True}}))


def run(model, search, turns=10):
    env = Env()
    out = S.run_episode(env, model, "m", None, turns,
                        config=search)
    return env, out


def test_reads_are_declared_tools():
    root = Path(S.__file__).resolve().parent
    declared = set(load_manifest(root / "openenv.yaml").tools)
    assert V.READS | V.CHEAP <= declared
    assert "advance_time" in declared - V.READS


def test_a_read_is_not_searched_and_width_one_is_the_loop():
    def script(turn, temp, k):
        return [READ, DONE][turn]
    m = Model(script)
    env, out = run(m, S.Search(width=4))
    # turn 0 read: 1 request; turn 1 finish: greedy + 3 samples
    assert [r["temperature"] for r in m.sent] == [0, 0] + [.7] * 3
    assert env.calls == [(READ[0], READ[1]), ("finish", {})]
    assert out["agent"] == "search_k4_decisions_judge_t0.7"
    m1 = Model(script)
    run(m1, S.Search(width=1))
    assert [r["temperature"] for r in m1.sent] == [0, 0]


def test_only_the_voted_step_reaches_the_gym():
    # greedy files the wrong code; two of three samples the leak
    def script(turn, temp, k):
        if turn == 1:
            return DONE
        return [FLOW, LEAK, WAIT, LEAK][k]
    env, out = run(Model(script),
                   S.Search(width=4, select=S.Select.VOTE))
    assert env.calls == [(LEAK[0], LEAK[1]), ("finish", {})]
    assert out["score"] == 0.5


def test_the_judge_reads_the_conversation_plus_one_turn():
    def script(turn, temp, k):
        return DONE if turn == 1 else [FLOW, LEAK, LEAK, WAIT][k]
    # sequential, so the candidates come in script order
    m = Model(script, verdict="<think>2? no</think> Step 4")
    env, _ = run(m, S.Search(width=4, parallel=False))
    assert env.calls[0] == (WAIT[0], WAIT[1])
    judged = [r for r in m.sent if r.get("tool_choice") == "none"]
    sample = m.sent[0]
    assert judged[0]["messages"][:-1] == sample["messages"]
    assert judged[0]["tools"] == sample["tools"]
    assert "Step 4: advance_time" in judged[0]["messages"][-1][
        "content"]


def test_an_unusable_verdict_falls_back_to_the_vote():
    def script(turn, temp, k):
        return DONE if turn == 1 else [FLOW, LEAK, LEAK, WAIT][k]
    env, _ = run(Model(script, verdict="hmm"), S.Search(width=4))
    assert env.calls[0] == (LEAK[0], LEAK[1])


def test_agreeing_candidates_skip_the_judge():
    m = Model(lambda turn, temp, k: DONE)
    run(m, S.Search(width=4))
    assert all(r.get("tool_choice") is None for r in m.sent)


def test_always_samples_every_turn_concurrently():
    m = Model(lambda turn, temp, k: [READ, DONE][turn],
              delay=0.1)
    t0 = time.perf_counter()
    _, out = run(m, S.Search(width=4, gate=S.Gate.ALWAYS))
    wall = time.perf_counter() - t0
    assert [r["temperature"] for r in m.sent] == [.7] * 8
    assert wall < 0.5  # 8 x 0.1 s one after another is 0.8 s
    by = out["profile"]["by_name"]
    assert by["llm.sample"]["count"] == 8
    assert by["search.decide"]["count"] == 2
    assert out["profile"]["meta"]["config"]["width"] == 4


def test_sequential_is_one_request_at_a_time():
    m = Model(lambda turn, temp, k: DONE, delay=0.1)
    t0 = time.perf_counter()
    run(m, S.Search(width=4, gate=S.Gate.ALWAYS, parallel=False))
    assert time.perf_counter() - t0 >= 0.4


def test_a_full_context_ends_the_episode_with_a_score():
    req = httpx.Request("POST", "http://model/v1/chat")
    full = BadRequestError(
        "maximum context length is 32768 tokens", body=None,
        response=httpx.Response(400, request=req))

    def script(turn, temp, k):
        if turn == 1:
            raise full
        return WAIT
    env, out = run(Model(script), S.Search(width=2))
    assert env.calls[-1] == ("finish", {})
    assert out["stopped"] == "context full"


def test_parse_choice():
    assert V.parse_choice("3", 4) == 2
    assert V.parse_choice("Step 9, no: 2", 4) == 1
    assert V.parse_choice("<think>1</think>none", 4) is None


ACK = ("acknowledge_alert", {"alert_id": "a1"})


def test_an_acknowledgement_is_not_searched():
    m = Model(lambda turn, temp, k: [ACK, DONE][turn])
    run(m, S.Search(width=4))
    # ack: 1 request; finish: greedy + 3 samples
    assert [r["temperature"] for r in m.sent] == [0, 0] + [.7] * 3


def test_adaptive_widens_only_on_disagreement():
    agree = Model(lambda turn, temp, k: DONE)
    run(agree, S.Search(width=4, gate=S.Gate.ADAPTIVE))
    # greedy + one sample, they agree: no widening, no judge
    assert [r["temperature"] for r in agree.sent] == [0, .7]

    def script(turn, temp, k):
        return DONE if turn == 1 else [FLOW, LEAK, LEAK, LEAK][k]
    split = Model(script)
    env, out = run(split, S.Search(width=4, gate=S.Gate.ADAPTIVE,
                                   select=S.Select.VOTE))
    temps = [r["temperature"] for r in split.sent]
    assert temps[:4] == [0, .7, .7, .7]  # widened to 4
    assert env.calls[0] == (LEAK[0], LEAK[1])
    assert out["agent"] == "search_k4_adaptive_vote_t0.7"
