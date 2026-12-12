"""The drift-check agent with a scripted model and a fake gym whose
refrigerant temperature falls a little more each day, with no
operator alarm."""

from datetime import datetime
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")

from assetopsgym import drift_check_agent as D  # noqa: E402
from test_checkin_agents import Model  # noqa: E402

START = "2026-06-01T00:00:00"
REF = D.P + "Liquid Refrigerant Evaporator Temperature"
FLOW = D.P + "Condenser Water Flow"


class Env:
    """Refrigerant temperature: normal 40, sd 1; from day 2 it falls
    `per_day` a day. The shift ends `end_day` days in; the episode
    after `days` advances."""

    def __init__(self, days=8, per_day=1.0, end_day=60):
        self.days, self.per_day, self.end_day = days, per_day, end_day
        self.day, self.calls = 0, []

    def reset(self, variant, seed):
        return NS(observation=NS(metadata={
            "instruction": "", "episode_id": "ep", "seed": 7,
            "sim_time": START, "site": "MAIN", "asset": "Chiller 6",
            "shift_end": f"2026-06-{1 + self.end_day:02d}T00:00:00"
            if self.end_day < 30 else "2026-07-31T00:00:00"}))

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
            return self._obs({
                "sim_time": f"2026-06-{1 + self.day:02d}T00:00:00",
                "new_alert_count": 0, "work_order_updates": []})
        if n == "history":
            day = (datetime.fromisoformat(a["start"])
                   - datetime.fromisoformat(START)).days
            # the readings of the day before the check at `day + 1`
            ref = 40.0 - self.per_day * max(0, day)
            rows = [{"timestamp": a["start"], D.RUN: 1.0,
                     REF: ref + (1 if i % 2 else -1),
                     FLOW: 2400.0 + (50 if i % 2 else -50)}
                    for i in range(96)]
            return self._obs({"observations": rows})
        if n == "sensor_stats":
            ref = 40.0 - self.per_day * max(0, self.day - 1)
            return self._obs({"stats": [
                {"sensor": REF, "count": 96, "mean": ref,
                 "stddev": 1.0},
                {"sensor": FLOW, "count": 96, "mean": 2400.0,
                 "stddev": 50.0}]})
        if n == "finish":
            return self._obs({}, done=True)
        return self._obs({"ok": True})


def filed(env):
    return [a for n, a in env.calls if n == "create_work_order"]


def test_files_on_drift_before_any_alarm():
    env = Env()
    llm = Model(lambda req: '{"decision": "FILE", "urgency": '
                '"URGENT", "reason": "growing"}')
    out = D.run_episode(env, llm, "m", "v", 50)
    [wo] = filed(env)
    assert wo["failure_code"] == "CH-REFLEAK" and wo["priority"] == 2
    # z reaches 3 on day 4 (40 -> 37): asked once, then filed
    assert len(llm.sent) == 1
    ask = llm.sent[0]["messages"][1]["content"]
    assert "+3.0 sd" in ask and "CH-REFLEAK" in ask
    assert "+1.0, +2.0, +3.0" in ask  # the trend, oldest first
    assert out["agent"] == "drift_check_z3_24h_llm"


def test_wait_asks_again_next_check():
    env = Env()
    llm = Model(lambda req: '{"decision": "WAIT", "reason": "noise"}')
    D.run_episode(env, llm, "m", "v", 50)
    assert not filed(env)
    assert len(llm.sent) == 4  # days 4..7, every check over z


def test_slow_drift_late_in_the_shift_is_planned():
    # 1 sd/day, trip at 7 sd: about 4 days to go from z=3, with 1 day
    # left -> the harness suggests PLANNED, and an unreadable reply
    # takes that call
    env = Env(end_day=5)
    llm = Model(lambda req: "hmm")
    D.run_episode(env, llm, "m", "v", 50)
    [wo] = filed(env)
    assert wo["priority"] == 4
    assert "FILE, PLANNED" in llm.sent[0]["messages"][1]["content"]


def test_rule_mode_needs_no_model():
    env = Env()
    out = D.run_episode(env, None, "m", "v", 50,
                        config=D.DriftCheck(decide="rule"))
    assert [w["failure_code"] for w in filed(env)] == ["CH-REFLEAK"]
    assert out["agent"] == "drift_check_z3_24h_rule"


def test_projection():
    rate, days, urgent = D.projection("CH-REFLEAK", [1, 2, 3, 4],
                                      24, 10)
    assert rate == 1 and days == 3 and urgent
    assert D.projection("CH-REFLEAK", [4], 24, 10) == (None, None,
                                                        True)
    _, days, urgent = D.projection("CH-CWFLOW", [2, 2.5, 3, 3.3],
                                   24, 20)
    assert days > 20 and not urgent  # 0.43 sd/day, 8.7 sd to go


def test_a_dead_history_feed_fails_the_episode():
    class Dead(Env):
        def step(self, action):
            if action.tool_name == "history":
                self.calls.append(("history", action.arguments))
                return self._obs({"error": "connection refused"})
            return super().step(action)
    with pytest.raises(RuntimeError, match="history failed"):
        D.run_episode(Dead(), None, "m", "v", 50,
                      config=D.DriftCheck(decide="rule"))
