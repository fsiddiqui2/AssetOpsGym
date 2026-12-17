"""The expert takes over from a student's mistakes. The fake gym
is test_expert_agent's, with suppress_alert's real reply."""

import json
from datetime import timedelta

import pytest

pytest.importorskip("openai")

from assetopsgym import correct_agent as C  # noqa: E402
from assetopsgym import expert_agent as E  # noqa: E402
from assetopsgym.profiling import Profiler  # noqa: E402

from test_expert_agent import START, Env  # noqa: E402


class Gym(Env):
    def step(self, action):
        n, a = action.tool_name, action.arguments
        if n != "suppress_alert":
            return super().step(action)
        self.calls.append((n, a))
        if a["rule"] not in E.RULES:
            return self._obs({"error": "unknown rule"})
        until = START + timedelta(hours=self.hours + a["hours"])
        return self._obs({"rule": a["rule"],
                          "shelved_until": until.isoformat()})


def transcript(run, tmp_path, monkeypatch) -> list[dict]:
    monkeypatch.setenv("AOG_PROFILE_DIR", str(tmp_path))
    run()
    return json.loads((tmp_path / "transcripts/ep.json").read_text())


def turns(messages: list[dict]) -> list:
    return [(m["content"], [(c["function"]["name"],
                             c["function"]["arguments"])
                            for c in m.get("tool_calls", [])])
            for m in messages if m["role"] == "assistant"]


def test_without_a_student_it_is_the_expert(tmp_path, monkeypatch):
    a = transcript(lambda: E.run_episode(
        Gym(), None, "expert", None, 60), tmp_path / "a", monkeypatch)
    b = transcript(lambda: C.run_episode(
        Gym(), None, "none", None, 60, Profiler(), 7),
        tmp_path / "b", monkeypatch)
    assert turns(a) == turns(b)
    assert all(m.get("train") for m in b if m["role"] == "assistant")


@pytest.mark.parametrize("seed", range(12))
def test_it_recovers_from_scripted_mistakes(seed, tmp_path,
                                            monkeypatch):
    monkeypatch.setattr(C, "P_LATER", 0.5)
    gym = Gym()
    ms = transcript(lambda: C.run_episode(
        gym, None, "scripted", None, 60, Profiler(), seed),
        tmp_path, monkeypatch)
    said = [m for m in ms if m["role"] == "assistant"]
    assert gym.hours == gym.days * 24  # drove the whole shift
    assert [a["failure_code"] for n, a in gym.calls
            if n == "create_work_order"] == ["CH-REFLEAK"]
    assert any(not m.get("train") for m in said)
    for m in said:  # what is trained always acts, with real rules
        if m.get("train"):
            assert m["tool_calls"]
            assert "power_while_on" not in json.dumps(m)
