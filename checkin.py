"""What the harness-driven agents (rule_check_agent, daily_agent)
show the model at each check-in, built from the gym's own tools.

The zero-shot agents (T9 batch of Dec 11) spent 59% of their
tool calls re-reading sensor_stats and 18% acknowledging alerts
one by one, and filed no work order in 120 episodes. These
agents take the clock and the bookkeeping off the model: the
harness advances time, reads the sensors and the alerts, and
hands the model a short digest to decide on. The digest holds
only what the agent could read itself through the same tools.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta

from assetopsgym.agent import call_tool, tool_data
from assetopsgym.profiling import Profiler

HISTORY_DAYS = 14  # the baseline window before the shift
TOP_SENSORS = 12


@dataclass(frozen=True, slots=True)
class Stat:
    mean: float
    std: float


def _iso(t: datetime) -> str:
    return t.replace(tzinfo=None).isoformat(timespec="seconds")


def parse_time(x) -> datetime:
    return datetime.fromisoformat(str(x).replace("Z", "+00:00")
                                  ).replace(tzinfo=None)


def stats(env, prof: Profiler, site: str, asset: str,
          start: datetime, end: datetime) -> dict[str, Stat]:
    """sensor_stats over [start, end] as {sensor: Stat}."""
    step = call_tool(env, prof, "sensor_stats", {
        "site_name": site, "asset_id": asset, "sensor": None,
        "start": _iso(start), "end": _iso(end)})
    if step.observation.error is not None:
        return {}
    data = tool_data(step.observation) or {}
    out = {}
    for s in data.get("stats", []) if isinstance(data, dict) else []:
        if s.get("count") and s.get("mean") is not None:
            out[s["sensor"]] = Stat(float(s["mean"]),
                                    float(s.get("stddev") or 0.0))
    return out


def sensor_lines(base: dict[str, Stat], now: dict[str, Stat]) -> str:
    """One line per sensor: last-24 h mean against the baseline,
    in baseline standard deviations, largest shift first."""
    rows = []
    for name, s in now.items():
        b = base.get(name)
        if b is None:
            continue
        z = (s.mean - b.mean) / b.std if b.std else 0.0
        rows.append((abs(z), f"- {name}: {s.mean:.2f} now vs "
                     f"{b.mean:.2f} normal ({z:+.1f} sd)"))
    rows.sort(reverse=True)
    return "\n".join(r for _, r in rows[:TOP_SENSORS]) or "(no data)"


def alert_lines(alerts: list[dict]) -> str:
    """Operator alarms one per line; analytics alerts counted per
    rule (they fire instantly and are noisy)."""
    alarms = [a for a in alerts if a.get("kind") == "operator_alarm"]
    noisy: dict[str, int] = {}
    for a in alerts:
        if a.get("kind") != "operator_alarm":
            noisy[a.get("rule", "?")] = noisy.get(a.get("rule", "?"),
                                                  0) + 1
    lines = [f"- OPERATOR ALARM {a.get('rule')} on {a.get('sensor')}"
             f" = {a.get('value')} at {a.get('time')}" for a in alarms]
    if noisy:
        lines.append("- analytics alerts (noisy): " + ", ".join(
            f"{r} x{n}" for r, n in sorted(noisy.items())))
    return "\n".join(lines) or "- none"


def update_lines(updates: list[dict]) -> str:
    return "\n".join(
        f"- {u.get('wonum')}: {u.get('status')}"
        + (f" ({u['note']})" if u.get("note") else "")
        for u in updates) or "- none"


@dataclass
class Clock:
    """The harness side of a check-in agent: advances time and
    keeps the baseline. `advance` returns (step, data)."""
    env: object
    prof: Profiler
    site: str
    asset: str
    now: datetime
    start_time: datetime
    base: dict

    @classmethod
    def start(cls, env, prof: Profiler, meta: dict) -> "Clock":
        now = parse_time(meta["sim_time"])
        site, asset = meta.get("site", "MAIN"), meta.get("asset",
                                                         "Chiller 6")
        base = stats(env, prof, site, asset,
                     now - timedelta(days=HISTORY_DAYS), now)
        return cls(env, prof, site, asset, now, now, base)

    def advance(self, hours: float):
        step = call_tool(self.env, self.prof, "advance_time",
                         {"hours": hours})
        data = tool_data(step.observation) if (
            step.observation.error is None) else {}
        data = data if isinstance(data, dict) else {}
        if data.get("sim_time"):
            self.now = parse_time(data["sim_time"])
        return step, data

    def alerts(self, since: datetime, advanced: dict) -> list[dict]:
        """The alerts an advance raised: all of them through
        list_alerts (advance_time's own list keeps only the newest
        30, which analytics noise can crowd out), or advance_time's
        list if that call fails."""
        if not advanced.get("new_alert_count"):
            return []
        step = call_tool(self.env, self.prof, "list_alerts", {
            "since": _iso(since), "limit": 200})
        data = (tool_data(step.observation)
                if step.observation.error is None else None)
        if not isinstance(data, dict) or "alerts" not in data:
            return list(advanced.get("new_alerts", []))
        return data["alerts"]

    def recent(self, hours: float) -> str:
        now = stats(self.env, self.prof, self.site, self.asset,
                    self.now - timedelta(hours=hours), self.now)
        return sensor_lines(self.base, now)

    def day(self) -> float:
        """Days since the shift started."""
        return (self.now - self.start_time).total_seconds() / 86400


def first_json(text: str) -> dict:
    """The first {...} object in a model reply, or {}."""
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    out = json.loads(text[start:i + 1])
                    return out if isinstance(out, dict) else {}
                except ValueError:
                    break
        start = text.find("{", start + 1)
    return {}
