"""The rule-check and daily agents with a scripted model and a fake
gym that moves a clock and raises one operator alarm."""

import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")

from assetopsgym import daily_agent as D  # noqa: E402
from assetopsgym import rule_check_agent as C  # noqa: E402
from assetopsgym.checkin import first_json, sensor_lines, Stat  # noqa

START = "2026-06-01T00:00:00"
ALARM = {"id": "a1", "time": "2026-06-03T00:00:00",
         "kind": "operator_alarm", "rule": "high_evaporator_approach",
         "sensor": "Evaporator Approach", "value": 4.2,
         "message": "", "acked": False}
NOISE = {**ALARM, "id": "a2", "kind": "analytics",
         "rule": "zscore_flow"}


def message(i, steps, text=""):
    calls = [NS(id=f"c{i}{k}", function=NS(
        name=n, arguments=json.dumps(a)))
        for k, (n, a) in enumerate(steps or [])]

    def dump(exclude_none):
        d = {"role": "assistant", "content": text}
        if calls:
            d["tool_calls"] = [{"id": c.id, "type": "function",
                                "function": {
                                    "name": c.function.name,
                                    "arguments": c.function.arguments}}
                               for c in calls]
        return d
    return NS(tool_calls=calls or None, content=text, model_dump=dump)


class Model:
    def __init__(self, script):
        self.script, self.sent = script, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **req):
        req = {**req, "messages": list(req["messages"])}
        self.sent.append(req)
        out = self.script(req)
        text, steps = (out, None) if isinstance(out, str) else ("", out)
        return NS(choices=[NS(message=message(len(self.sent), steps,
                                              text))],
                  usage=NS(prompt_tokens=100, completion_tokens=10))


class Env:
    """Day 2's advance raises the alarm (with analytics noise);
    the shift ends after `days` days."""

    def __init__(self, days=5):
        self.days, self.day, self.calls = days, 0, []

    def reset(self, variant, seed):
        return NS(observation=NS(metadata={
            "instruction": "Keep the chiller running.",
            "episode_id": "ep", "seed": 7, "sim_time": START,
            "shift_end": "2026-07-31T00:00:00", "site": "MAIN",
            "asset": "Chiller 6"}))

    def list_tools(self):
        return [NS(name=n, description="", input_schema=None)
                for n in ("sensor_stats", "advance_time", "finish",
                          "acknowledge_alert", "list_alerts",
                          "create_work_order", "investigate")]

    def _obs(self, data, done=False):
        meta = {"result": {"variant": "fake"}} if done else {}
        return NS(done=done, reward=0.5 if done else 0.0,
                  observation=NS(error=None, metadata=meta,
                                 result={"data": data}))

    def step(self, action):
        n, a = action.tool_name, action.arguments
        self.calls.append((n, a))
        if n == "advance_time":
            self.day += 1
            if self.day >= self.days:
                return self._obs({}, done=True)
            alarm = self.day == 2
            return self._obs({
                "sim_time": f"2026-06-0{1 + self.day}T00:00:00",
                "sim_hours_advanced": 24,
                "new_alert_count": 2 if alarm else 0,
                "work_order_updates": []})
        if n == "list_alerts":
            return self._obs({"alerts": [ALARM, NOISE]
                              if self.day == 2 else []})
        if n == "sensor_stats":
            mean = 4.0 if self.day >= 2 else 2.0
            return self._obs({"stats": [{
                "sensor": "Evaporator Approach", "count": 96,
                "mean": mean, "stddev": 0.5}]})
        if n == "finish":
            return self._obs({}, done=True)
        return self._obs({"ok": True})


def run_c(reply):
    env, llm = Env(), Model(lambda req: reply)
    out = C.run_episode(env, llm, "m", "v", 50)
    return env, llm, out


def test_rule_check_files_the_alarm_code_when_the_model_agrees():
    env, llm, out = run_c('{"decision": "FILE", "reason": "trend"}')
    filed = [a for n, a in env.calls if n == "create_work_order"]
    assert [a["failure_code"] for a in filed] == ["CH-REFLEAK"]
    assert len(llm.sent) == 1  # asked once, about the alarm only
    ask = llm.sent[0]["messages"][1]["content"]
    assert "OPERATOR ALARM high_evaporator_approach" in ask
    assert "+4.0 sd" in ask  # 4.0 now vs 2.0 normal, sd 0.5
    assert out["agent"] == "rule_check_24h" and out["stopped"] is None


def test_rule_check_waits_when_the_model_vetoes():
    env, _, _ = run_c('{"decision": "WAIT", "reason": "blip"}')
    assert not [n for n, _ in env.calls if n == "create_work_order"]


def test_daily_offers_no_clock_and_acts_on_a_tool_call():
    def script(req):
        names = {t["function"]["name"] for t in req["tools"]}
        assert "advance_time" not in names
        assert "acknowledge_alert" not in names
        alarm = "OPERATOR ALARM" in req["messages"][1]["content"]
        if alarm and req["messages"][-1]["role"] == "user":
            return [("create_work_order",
                     {"failure_code": "CH-REFLEAK"})]
        return "waiting: all normal"
    env, llm = Env(), Model(script)
    out = D.run_episode(env, llm, "m", "v", 50)
    filed = [a for n, a in env.calls if n == "create_work_order"]
    assert [a["failure_code"] for a in filed] == ["CH-REFLEAK"]
    # the clock moved only through the harness, one day at a time
    adv = [a for n, a in env.calls if n == "advance_time"]
    assert adv and all(a == {"hours": 24.0} for a in adv)
    # every check-in is a fresh two-message prompt plus its own turns
    assert all(len(r["messages"]) <= 4 for r in llm.sent)
    assert out["agent"] == "daily_24h_c4"


def test_daily_refuses_tools_it_did_not_offer():
    calls = iter([[("advance_time", {"hours": 100})]])

    def script(req):
        return next(calls, "ok")
    env = Env(days=2)
    D.run_episode(env, Model(script), "m", "v", 50)
    adv = [a for n, a in env.calls if n == "advance_time"]
    assert {"hours": 100} not in adv


def test_helpers():
    assert first_json('sure {"decision": "WAIT"} ok') == {
        "decision": "WAIT"}
    assert first_json("no json") == {}
    lines = sensor_lines({"a": Stat(1.0, 0.5), "b": Stat(5, 1)},
                         {"a": Stat(1.1, 0), "b": Stat(8, 0)})
    assert lines.splitlines()[0].startswith("- b: 8.00")
