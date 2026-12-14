"""The memory and reflection agents with a scripted model and a
fake gym."""

import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")

from assetopsgym import memory_agent as M  # noqa: E402
from assetopsgym import reflect_agent as R  # noqa: E402

READ = ("sensor_stats", {"sensor": "Evaporator Approach"})
WAIT = ("advance_time", {"hours": 24})
LEAK = ("create_work_order", {"failure_code": "CH-REFLEAK"})
FLOW = ("create_work_order", {"failure_code": "CH-CWFLOW"})
DONE = ("finish", {})


def message(i: int, step: tuple | None, text: str = ""):
    calls = [] if step is None else [NS(
        id=f"c{i}", function=NS(name=step[0],
                                arguments=json.dumps(step[1])))]

    def dump(exclude_none):
        d = {"role": "assistant", "content": text}
        if calls:
            d["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {
                    "name": c.function.name,
                    "arguments": c.function.arguments}}
                for c in calls]
        return d
    return NS(tool_calls=calls or None, content=text,
              model_dump=dump)


class Model:
    """`script(request)` names each reply's step (None: text
    only); every request is kept, with a copy of its messages."""

    def __init__(self, script):
        self.script, self.sent = script, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **req):
        req = {**req, "messages": list(req["messages"])}
        self.sent.append(req)
        out = self.script(req)
        text, step = (out, None) if isinstance(out, str) else ("", out)
        return NS(choices=[NS(message=message(len(self.sent), step,
                                              text))],
                  usage=NS(prompt_tokens=100, completion_tokens=10))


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
                                 result={"data": {"n": len(
                                     self.calls)}}))


def last(req) -> str:
    return str(req["messages"][-1].get("content") or "")


def critiquing(req) -> bool:
    return last(req).startswith("You are about to carry out")


# ---- reflection ---------------------------------------------------

def test_a_read_is_not_critiqued_and_zero_rounds_is_the_loop():
    steps = iter([READ, DONE])
    m = Model(lambda req: DONE if critiquing(req) else next(steps))
    env = Env()
    out = R.run_episode(env, m, "m", None, 5,
                        config=R.Reflect(rounds=1))
    # read: 1 request; finish: proposal + 1 critique
    assert len(m.sent) == 3 and critiquing(m.sent[2])
    assert env.calls == [READ, ("finish", {})]
    assert out["agent"] == "reflect_r1"
    steps = iter([READ, DONE])
    m0 = Model(lambda req: next(steps))
    R.run_episode(Env(), m0, "m", None, 5,
                  config=R.Reflect(rounds=0))
    assert len(m0.sent) == 2


def test_a_revised_step_replaces_the_proposal():
    def script(req):
        if critiquing(req):
            return LEAK if "CH-CWFLOW" in last(req) else DONE
        return DONE if len(req["messages"]) > 2 else FLOW
    m = Model(script)
    env = Env()
    R.run_episode(env, m, "m", None, 5, config=R.Reflect(rounds=1))
    assert env.calls[0] == LEAK  # never FLOW
    # the critique asked about FLOW and saw the conversation
    assert "CH-CWFLOW" in last(m.sent[1])
    assert m.sent[1]["messages"][:-1] == m.sent[0]["messages"]
    # the critique prompt did not join the conversation: the
    # next turn's proposal sees only the revised step
    proposal = [r for r in m.sent if not critiquing(r)][-1]
    assert not any(critiquing({"messages": [x]})
                   for x in proposal["messages"])
    assert "CH-REFLEAK" in json.dumps(proposal["messages"][2])


def test_rounds_continue_until_the_step_holds_up():
    seen = []

    def script(req):
        if critiquing(req) and "finish" in last(req):
            return DONE
        if critiquing(req):
            seen.append(last(req))
            return [WAIT, LEAK, LEAK][len(seen) - 1]
        return DONE if len(req["messages"]) > 2 else FLOW
    env = Env()
    R.run_episode(env, Model(script), "m", None, 2,
                  config=R.Reflect(rounds=3))
    # FLOW -> WAIT -> LEAK -> LEAK (held): three critiques
    assert len(seen) == 3 and env.calls[0] == LEAK


def test_a_critique_without_a_tool_call_keeps_the_proposal():
    def script(req):
        if critiquing(req):
            return "I think it is fine."
        return DONE if len(req["messages"]) > 2 else LEAK
    env = Env()
    R.run_episode(env, Model(script), "m", None, 5,
                  config=R.Reflect(rounds=2))
    assert env.calls[0] == LEAK


# ---- memory -------------------------------------------------------

def test_turns_keep_each_call_with_its_results():
    msgs = [{"role": "system"}, {"role": "user"},
            {"role": "assistant"}, {"role": "tool"},
            {"role": "tool"}, {"role": "assistant"},
            {"role": "user"}, {"role": "assistant"}]
    assert [len(t) for t in M.turns(msgs)] == [3, 2, 1]


def notes_request(req) -> bool:
    return "tools" not in req


def test_old_turns_fold_into_notes_and_the_prompt_stays_small():
    folds = []

    def script(req):
        if notes_request(req):
            folds.append(req)
            return f"log v{len(folds)}"
        return READ
    m = Model(script)
    env = Env()
    out = M.run_episode(env, m, "m", None, 12,
                        config=M.Memory(window=4))
    chats = [r for r in m.sent if not notes_request(r)]
    # every chat request: head + at most `window` turns of 2 msgs
    assert max(len(r["messages"]) for r in chats) <= 2 + 4 * 2
    # a fold when more than 4 turns are unfolded, keeping 2:
    # before turns 5, 8 and 11 (0-based)
    assert len(folds) == 3
    first = folds[0]["messages"][1]["content"]
    assert "(empty)" in first and first.count("You: ") == 3
    assert "Result: " in first
    assert "log v1" in folds[1]["messages"][1]["content"]
    # after a fold the opening message carries the notes, and
    # the kept turns start with an assistant message
    after = chats[-1]["messages"]
    assert "log v3" in after[1]["content"]
    assert after[2]["role"] == "assistant"
    assert len(env.calls) == 13  # 12 reads, then finish
    assert out["agent"] == "memory_w4"


def test_a_short_episode_never_folds():
    steps = iter([READ, READ, DONE])
    m = Model(lambda req: next(steps))
    M.run_episode(Env(), m, "m", None, 10,
                  config=M.Memory(window=8))
    assert not any(notes_request(r) for r in m.sent)


def test_every_configurable_agent_plugs_into_rollouts():
    import argparse
    import importlib

    from assetopsgym.rollouts import AGENTS, CONFIGURABLE
    p = argparse.ArgumentParser()
    mods = [importlib.import_module(AGENTS[n]) for n in CONFIGURABLE]
    for mod in mods:
        mod.add_args(p)  # flags must not clash
    a = p.parse_args([])
    for name, mod in zip(CONFIGURABLE, mods):
        assert mod.NAME == name
        assert mod.from_args(a).label.startswith(name + "_")
