"""The T12 expert on a fake gym whose refrigerant temperature falls
a little more each day: its turns go through the tool loop's own
control flow, it files when drift_check would, and the transcript
shows only what the student could read itself."""

import json
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")

from assetopsgym import expert_agent as E  # noqa: E402

START = datetime(2026, 6, 1)
REF = E.WATCH[1][0]
FLOW = E.WATCH[0][0]
EFF = E.WATCH[2][0]
RUN = "Chiller 6 Run Status"


class Env:
    """Refrigerant temperature: normal 40, sd 1; from day `onset` it
    falls `per_day` a day. A 20-day shift. With `chatter`, the
    efficiency sensor spikes: its mean jumps, its median does not."""

    def __init__(self, onset=6, per_day=1.0, days=20, chatter=False,
                 eff_rise=None, trip_day=None):
        self.onset, self.per_day, self.days = onset, per_day, days
        self.chatter = chatter
        self.eff_rise = eff_rise  # sd/day the efficiency mean climbs
        self.trip_day = trip_day
        self.hours, self.calls = 0.0, []

    def reset(self, variant, seed):
        end = START + timedelta(days=self.days)
        return NS(observation=NS(metadata={
            "instruction": "Keep the chiller running.",
            "episode_id": "ep", "seed": 7,
            "sim_time": START.isoformat(), "site": "MAIN",
            "asset": "Chiller 6", "shift_end": end.isoformat()}))

    def list_tools(self):
        return [NS(name=n, description="", input_schema=None)
                for n in ("sensor_stats", "history", "advance_time",
                          "suppress_alert", "create_work_order",
                          "finish")]

    def ref_at(self, day: float) -> float:
        return 40.0 - self.per_day * max(0.0, day - self.onset)

    def _obs(self, data, done=False):
        meta = {"result": {"variant": "fake"}} if done else {}
        return NS(done=done, reward=0.9 if done else 0.0,
                  observation=NS(error=None, metadata=meta,
                                 result={"data": data}))

    def step(self, action):
        n, a = action.tool_name, action.arguments
        self.calls.append((n, a))
        if n == "advance_time":
            self.hours += a["hours"]
            done = self.hours >= self.days * 24
            trip = (self.trip_day is not None and self.hours - a["hours"]
                    < self.trip_day * 24 <= self.hours)
            return self._obs({
                "sim_time": (START + timedelta(hours=self.hours)
                             ).isoformat(),
                "sim_hours_advanced": a["hours"],
                "new_alert_count": int(trip),
                "new_alerts": [{"kind": "operator_alarm",
                                "rule": "chiller_trip"}] if trip else [],
                "work_order_updates": []}, done=done)
        if n == "history":
            day = (datetime.fromisoformat(a["start"]) - START).days
            ref = self.ref_at(day)
            rows = [{"timestamp": a["start"], RUN: 1.0,
                     REF: ref + (1 if i % 2 else -1),
                     FLOW: 2400.0 + (50 if i % 2 else -50),
                     EFF: 0.65 + (0.01 if i % 2 else -0.01)}
                    for i in range(96)]
            return self._obs({"observations": rows})
        if n == "sensor_stats":
            t0 = datetime.fromisoformat(a["start"])
            day = (t0 - START).total_seconds() / 86400
            if day < 0:  # the baseline
                mean, sd = {REF: 40.0, FLOW: 2400.0,
                            EFF: 0.65}[a["sensor"]], {
                    REF: 1.0, FLOW: 50.0, EFF: 0.01}[a["sensor"]]
                peak = mean + sd
            else:
                mean = {REF: self.ref_at(day), FLOW: 2400.0,
                        EFF: 0.65}[a["sensor"]]
                sd, peak = 1.0, mean + 1
                if self.chatter and a["sensor"] == EFF:
                    mean, peak = 0.70, 1.9
                if self.eff_rise and a["sensor"] == EFF:
                    mean = 0.65 + 0.01 * self.eff_rise * day
                if (self.trip_day is not None and a["sensor"] == FLOW
                        and day + 1 >= self.trip_day > day - 2):
                    mean, peak = 400.0, 2450.0
            return self._obs({"stats": [{
                "sensor": a["sensor"], "count": 96, "mean": mean,
                "stddev": sd, "max": peak}]})
        if n == "finish":
            return self._obs({}, done=True)
        return self._obs({"ok": True})


def filed(env):
    return [a for n, a in env.calls if n == "create_work_order"]


def test_files_the_leak_once_and_drives_the_whole_shift(tmp_path,
                                                        monkeypatch):
    monkeypatch.setenv("AOG_PROFILE_DIR", str(tmp_path))
    env = Env()
    out = E.run_episode(env, None, "expert", "v", 60)
    [wo] = filed(env)
    assert wo["failure_code"] == "CH-REFLEAK"
    assert out["agent"] == "expert_z3_72h"
    hours = sum(a["hours"] for n, a in env.calls if n == "advance_time")
    assert hours == 20 * 24  # the clock reaches the shift's end
    # the transcript is the tool loop's: system, user, then turns
    [t] = list((tmp_path / "transcripts").glob("*.json"))
    msgs = json.loads(t.read_text())
    assert [m["role"] for m in msgs[:3]] == ["system", "user",
                                             "assistant"]
    assert json.loads((tmp_path / "tools.json").read_text())
    # history calls decide but are never shown to the student
    shown = [c["function"]["name"] for m in msgs
             if m["role"] == "assistant" for c in m["tool_calls"]]
    assert "history" not in shown
    assert any(n == "history" for n, _ in env.calls)
    # every tool result ends with the tool loop's budget line
    tools = [m for m in msgs if m["role"] == "tool"]
    assert all("[turns left:" in m["content"] for m in tools)
    said = " ".join(m["content"] for m in msgs
                    if m["role"] == "assistant")
    assert "CH-REFLEAK fault" in said
    assert len([m for m in msgs if m["role"] == "assistant"]) <= 8


def test_the_alert_rules_are_silenced_and_renewed():
    env = Env(days=20)
    E.run_episode(env, None, "expert", "v", 60)
    times, h = [], 0.0
    for n, a in env.calls:
        if n == "advance_time":
            h += a["hours"]
        if n == "suppress_alert" and a["rule"] == E.RULES[0]:
            times.append(h)
    assert times[0] == 0
    # renewed before each week runs out
    assert all(b - a <= E.SILENCE_H for a, b in zip(times, times[1:]))
    assert len(times) >= 3


def test_a_chattering_mean_is_not_filed():
    env = Env(onset=99, chatter=True)
    out = E.run_episode(env, None, "expert", "v", 60)
    assert not filed(env)
    assert out["agent"] == "expert_z3_72h"


def test_keep_alerts_skips_the_silencing():
    env = Env(onset=99)
    E.run_episode(env, None, "expert", "v", 60,
                  config=E.Expert(silence=False))
    assert not [n for n, _ in env.calls if n == "suppress_alert"]


def test_a_steady_visible_climb_is_filed_before_the_median_flags():
    # the efficiency mean climbs 0.5 sd/day; the hidden median stays
    # flat, so only the climbing trend can file it
    env = Env(onset=99, eff_rise=0.5, days=30)
    E.run_episode(env, None, "expert", "v", 60)
    [wo] = filed(env)
    assert wo["failure_code"] == "CH-COMPWEAR"


def test_a_trip_is_named_not_called_chatter(tmp_path, monkeypatch):
    monkeypatch.setenv("AOG_PROFILE_DIR", str(tmp_path))
    env = Env(onset=99, trip_day=10)
    E.run_episode(env, None, "expert", "v", 60)
    assert not filed(env)
    [t] = list((tmp_path / "transcripts").glob("*.json"))
    said = " ".join(m["content"] for m in json.loads(t.read_text())
                    if m["role"] == "assistant")
    assert "chiller_trip" in said


def test_a_jump_that_holds_is_not_a_climb():
    # a chattering flow mean: normal, then -5.6 and -5.7 sd for good
    env = Env(onset=99)
    script = E.Script.__new__(E.Script)
    script.cfg = E.DEFAULT
    flow = E.WATCH[0][0]
    script.shown = {flow: [-0.2, 5.6, 5.7]}
    assert not script.rising(flow)
    script.shown = {flow: [5.6, 5.7, 7.1]}
    assert not script.rising(flow)
    script.shown = {flow: [1.4, 2.6, 3.1]}  # cw_parts_wait's climb
    assert script.rising(flow)
    assert env  # the fake gym is not needed here
