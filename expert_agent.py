"""Expert transcripts for fine-tuning tool_loop (T12).

    uv run python -m assetopsgym.expert_agent --envs 4 \\
      --episodes 380 --variant <all 38 suite variants> --seed0 1000

Why: the zero-shot tool loop scores at the do-nothing level (T9):
it reads sensor_stats over and over, never files a work order and
runs out of turns or context. drift_check scores 0.88, but only
because its harness reads the sensors and moves the clock. This
agent plays drift_check's policy through the tool loop's own
interface, so its transcripts are what a fine-tuned tool loop
should say and call, turn for turn.

Every turn is a real call through agent.drive(), the tool loop's
control flow, so each tool result, nudge and budget line is
formatted exactly as the tool loop sees it at test time. The
model's turns are scripted:

    turn 0: silence the alert rules (alerts cost context and
            drift_check does not use them) and read each fault
            sensor's sensor_stats over the 14 days before the shift;
    then:   say what the last checks show, file a work order when
            the expert does, renew the silencing every week,
            advance_time(--step-hours) and read the three sensors'
            sensor_stats over the last 24 h.

The decisions are drift_check's (the rule, no model): running-tick
medians from history calls that stay out of the transcript, so the
teacher sees a little more than the student (the median ignores a
chattering sensor's spikes, which move sensor_stats' mean). The
written reason quotes only what the transcript shows: each
sensor's last-24 h mean against its baseline, in baseline sd.

With AOG_PROFILE_DIR set each episode's transcript is saved as the
tool loop's are (transcripts/<episode id>.json), with the tools'
schemas once in tools.json; t12/build_sft.py turns them into
training examples.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

from assetopsgym.agent import (begin, drive, first_messages, report,
                               tool_specs)
from assetopsgym.checkin import HISTORY_DAYS, _iso, parse_time
from assetopsgym.drift_check_agent import (WATCH, baseline, projection,
                                           readings, zscores)
from assetopsgym.profiling import Profiler

NAME = "expert"
DEFAULT_LIMIT = 60  # turns: the tool loop's own default, so the
# budget line in every tool result reads as it will at test time
RULES = ("low_condenser_water_flow", "high_evaporator_approach",
         "compressor_load_mismatch", "supply_above_setpoint",
         "high_kw_per_ton", "supply_below_setpoint", "power_while_off")
SHORT = {WATCH[0][0]: "Condenser Water Flow",
         WATCH[1][0]: "Evaporator Refrigerant Temp",
         WATCH[2][0]: "Chiller Efficiency"}


@dataclass(frozen=True, slots=True)
class Expert:
    z: float = 3.0  # drift_check's flag
    step_hours: float = 72.0  # hours between checks: 20 turns keep a
    # 60-day transcript near 23k tokens (48 h: ~31k, past a 32k window)
    silence: bool = True  # suppress_alert every rule, weekly

    @property
    def label(self) -> str:
        return (f"{NAME}_z{self.z:g}_{self.step_hours:g}h"
                + ("" if self.silence else "_alerts"))


DEFAULT = Expert()
SILENCE_H = 168.0


@dataclass
class Call:
    """An OpenAI-style tool call, as agent.drive() reads it."""
    id: str
    name: str
    args: dict

    @property
    def function(self):
        return NS(name=self.name, arguments=json.dumps(self.args))


@dataclass
class Message:
    """A scripted assistant turn with the shape of the SDK's
    ChatCompletionMessage that agent.drive() needs."""
    content: str
    tool_calls: list[Call] = field(default_factory=list)

    def model_dump(self, exclude_none: bool = False) -> dict:
        return {"role": "assistant", "content": self.content,
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.name,
                                             "arguments": json.dumps(
                                                 c.args)}}
                               for c in self.tool_calls]}


def visible_stats(messages: list, ids: dict[str, str]) -> dict:
    """{sensor: (mean, sd, max)} from the sensor_stats results the
    transcript shows, by tool_call_id."""
    out = {}
    for m in messages:
        if m.get("role") != "tool" or m.get("tool_call_id") not in ids:
            continue
        try:
            data = json.loads(m["content"].split("\n[")[0])
        except ValueError:
            continue
        for s in data.get("stats", []) if isinstance(data, dict) else []:
            if s.get("count") and s.get("mean") is not None:
                out[ids[m["tool_call_id"]]] = (
                    float(s["mean"]), float(s.get("stddev") or 0.0),
                    float(s.get("max") or s["mean"]))
    return out


def shown_z(base: dict, now: dict) -> dict[str, float]:
    """Each watched sensor's last-24 h mean against its baseline,
    in baseline sd, signed so a fault is positive."""
    out = {}
    for name, sign, _ in WATCH:
        b, n = base.get(name), now.get(name)
        if b and n and b[1] > 0:
            out[name] = sign * (n[0] - b[0]) / b[1]
    return out


def direction(name: str) -> int:
    return next(s for n, s, _ in WATCH if n == name)


def fmt(z: float) -> str:
    """+1.2 / -0.4, and 0 without a sign."""
    z = round(z, 1)
    return "0.0" if z == 0 else f"{z:+.1f}"


def reading_line(name: str, now: dict, z: float | None) -> str:
    if name not in now or z is None:
        return f"{SHORT[name]} n/a"
    sign = next(s for n, s, _ in WATCH if n == name)
    return f"{SHORT[name]} {now[name][0]:,.2f} ({fmt(sign * z)} sd)"


class Script:
    """The expert's turns. decide(turn) returns the next assistant
    message; the history calls behind each decision go straight to
    the gym and stay out of the transcript."""

    def __init__(self, env, prof: Profiler, meta: dict,
                 messages: list, cfg: Expert):
        self.env, self.prof, self.cfg = env, prof, cfg
        self.messages = messages
        self.site = meta.get("site", "MAIN")
        self.asset = meta.get("asset", "Chiller 6")
        self.start = parse_time(meta["sim_time"])
        self.end = (parse_time(meta["shift_end"])
                    if meta.get("shift_end")
                    else self.start + timedelta(days=60))
        self.now = self.start
        self.n = 0  # call ids
        self.base_ids: dict[str, str] = {}
        self.now_ids: dict[str, str] = {}
        self.silenced_at: datetime | None = None
        self.filed: set[str] = set()
        self.hidden_z: dict[str, list[float]] = {n: [] for n, _, _ in WATCH}
        self.shown: dict[str, list[float]] = {n: [] for n, _, _ in WATCH}
        self.hidden_base = baseline(readings(
            env, prof, self.site, self.asset,
            self.start - timedelta(days=HISTORY_DAYS), self.start))
        self.decisions: list[str] = []
        self.hidden_at: dict[datetime, dict[str, float]] = {}

    def call(self, name: str, args: dict) -> Call:
        self.n += 1
        return Call(f"call_{self.n}", name, args)

    def stats_call(self, sensor: str, start: datetime,
                   end: datetime) -> Call:
        return self.call("sensor_stats", {
            "site_name": self.site, "asset_id": self.asset,
            "sensor": sensor, "start": _iso(start), "end": _iso(end)})

    def silence(self) -> list[Call]:
        self.silenced_at = self.now
        return [self.call("suppress_alert",
                          {"rule": r, "hours": SILENCE_H})
                for r in RULES]

    def reads(self, at: datetime) -> list[Call]:
        """The three sensors over the 24 h before `at`."""
        calls = []
        self.now_ids = {}
        for name, _, _ in WATCH:
            c = self.stats_call(name, at - timedelta(hours=24), at)
            self.now_ids[c.id] = name
            calls.append(c)
        return calls

    def advance(self) -> tuple[list[Call], datetime]:
        hours = min(self.cfg.step_hours,
                    (self.end - self.now).total_seconds() / 3600)
        at = self.now + timedelta(hours=hours)
        return [self.call("advance_time", {"hours": hours})], at

    def __call__(self, turn: int) -> Message:
        if turn == 0:
            return self.first()
        return self.check()

    def first(self) -> Message:
        calls = self.silence() if self.cfg.silence else []
        for name, _, _ in WATCH:
            c = self.stats_call(
                name, self.start - timedelta(days=HISTORY_DAYS),
                self.start)
            self.base_ids[c.id] = name
            calls.append(c)
        adv, at = self.advance()
        calls += adv + self.reads(at)
        self.now = at
        text = ("Start of shift. Analytics alerts are noisy, so I will "
                "silence the alert rules and watch the three sensors "
                "that show the chiller's faults directly: Condenser "
                "Water Flow (falls with condenser fouling, CH-CWFLOW), "
                "Liquid Refrigerant Evaporator Temperature (falls with "
                "a refrigerant leak, CH-REFLEAK) and Chiller Efficiency "
                "(kW/ton, rises with compressor wear, CH-COMPWEAR). "
                "First their normal range over the 14 days before the "
                f"shift, then I advance {self.cfg.step_hours:g} h and "
                "compare the last day with it.")
        return Message(text, calls)

    def check(self) -> Message:
        base = visible_stats(self.messages, self.base_ids)
        now = visible_stats(self.messages, self.now_ids)
        seen = shown_z(base, now)
        for name in seen:
            self.shown[name].append(seen[name])
        hidden = self.hidden(self.now)
        for name, z in hidden.items():
            self.hidden_z[name].append(z)
        day = (self.now - self.start).total_seconds() / 86400
        left = (self.end - self.now).total_seconds() / 86400
        total = (self.end - self.start).total_seconds() / 86400
        parts = [f"Day {day:.0f} of {total:.0f}. Last 24 h against the "
                 "2 weeks before the shift: " + ", ".join(
                     reading_line(n, now, seen.get(n))
                     for n, _, _ in WATCH) + "."]
        calls: list[Call] = []
        tripped = self.tripped()
        if tripped:
            parts.append("The chiller tripped since my last check "
                         "(chiller_trip alarm), so this window's "
                         "readings include the shutdown.")
        for name, _, code in WATCH:
            hz, sz = hidden.get(name), seen.get(name)
            if code in self.filed:
                continue
            rising = not tripped and self.rising(name)
            if (hz is not None and hz >= self.cfg.z) or rising:
                rate, days, urgent = projection(
                    code, self.hidden_z[name], self.cfg.step_hours,
                    left)
                parts.append(self.file_text(name, code, sz, rate, days,
                                            urgent, left))
                calls.append(self.call("create_work_order", {
                    "description": f"{code}: {SHORT[name]} drifting "
                                   "away from normal",
                    "failure_code": code,
                    "priority": 2 if urgent else 4,
                    "notes": f"{SHORT[name]} "
                             f"{fmt(direction(name) * sz)} sd from normal"
                             if sz is not None else "sensor drift"}))
                self.filed.add(code)
                self.decisions.append(
                    f"day {day:.0f}: {code} "
                    f"{'URGENT' if urgent else 'PLANNED'}")
            elif sz is not None and sz >= self.cfg.z and not tripped:
                parts.append(self.spike_text(name, now, base, sz)
                             if self.jumped(name) else
                             f"{SHORT[name]} is at "
                             f"{fmt(direction(name) * sz)} sd but has "
                             "not shifted steadily; watching it.")
        if len(parts) == 1:
            parts.append("Nothing has moved past 3 sd; no fault yet."
                         if not self.filed else
                         "No new fault; the open order stands.")
        if left <= 0:  # the advance that ends the shift is done
            return Message(" ".join(parts), [self.call("finish", {})])
        if self.cfg.silence and self.silenced_at is not None and (
                self.now - self.silenced_at).total_seconds() / 3600 \
                + self.cfg.step_hours > SILENCE_H:
            calls += self.silence()
            parts.append("Renewing the alert silencing.")
        adv, at = self.advance()
        parts.append(f"Advancing {adv[0].args['hours']:g} h.")
        calls += adv + self.reads(at)
        self.now = at
        return Message(" ".join(parts), calls)

    def hidden(self, at: datetime) -> dict[str, float]:
        """The running-tick medians' shift over the 24 h before
        `at`, from calls that stay out of the transcript."""
        if at not in self.hidden_at:
            self.hidden_at[at] = zscores(self.hidden_base, readings(
                self.env, self.prof, self.site, self.asset,
                at - timedelta(hours=24), at))
        return self.hidden_at[at]

    def rising(self, name: str) -> bool:
        """The shown shift has climbed over the last three checks to
        past the flag: a developing fault even before the hidden
        median says so (a chattering mean jumps; it does not climb).
        On the first 66 dev episodes a jump-then-hold read as a climb
        and cost healthy_chatter a false dispatch."""
        s = self.shown[name][-3:]
        return (len(s) == 3 and s[0] < s[1] < s[2]
                # it climbed from below the flag, in steps no bigger
                # than the flag: a jump that then holds is not a drift
                and 0.5 <= s[0] < self.cfg.z and s[2] >= self.cfg.z
                and s[1] - s[0] <= self.cfg.z
                and s[2] - s[1] <= self.cfg.z)

    def jumped(self, name: str) -> bool:
        """Past the flag out of nowhere: the check before was near
        normal."""
        s = self.shown[name]
        return len(s) < 2 or s[-2] < 1.5

    def tripped(self) -> bool:
        """The last advance_time result shows a chiller trip."""
        for m in reversed(self.messages):
            if m.get("role") == "tool" and \
                    "sim_hours_advanced" in (m.get("content") or ""):
                return '"chiller_trip"' in m["content"]
        return False

    def file_text(self, name: str, code: str, sz: float | None,
                  rate: float | None, days: float | None,
                  urgent: bool, left: float) -> str:
        sign = direction(name)
        trend = [sign * x for x in self.shown[name][-4:]]
        moved = (f"{SHORT[name]} is {fmt(sign * sz)} sd from normal, "
                 f"{'down' if sign < 0 else 'up'} as {code} moves it"
                 if sz is not None
                 else f"{SHORT[name]} has left its normal range")
        if len(trend) > 1:
            moved += (", and has kept moving over my last checks ("
                      + ", ".join(fmt(x) for x in trend) + ")")
        if days is None:
            when = ("it is still growing, so it can trip before the "
                    "shift ends")
        else:
            when = (f"at its pace it reaches a trip in about "
                    f"{days:.0f} days, with {left:.0f} days of the shift "
                    "left")
        how = ("filing an urgent corrective order (priority 2)"
               if urgent else
               "it cannot fail before the shift ends, so a planned "
               "order (priority 4) avoids a rushed visit")
        return (f"{moved}: a developing {code} fault. {when.capitalize()}; "
                f"{how}.")

    def spike_text(self, name: str, now: dict, base: dict,
                   sz: float) -> str:
        return (f"{SHORT[name]}'s mean jumped to "
                f"{fmt(direction(name) * sz)} sd from near normal at "
                "my last check: a sudden jump (spikes, or the chiller "
                "stopping), not the steady drift a fault makes. Not "
                "filing; I will see if it holds at the next check.")


def run_episode(env, llm, model: str, variant: str | None,
                max_turns: int, prof: Profiler | None = None,
                seed: int | None = None,
                config: Expert = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["config"] = asdict(config)
    tools = tool_specs(env)
    save_tools(tools)
    messages = first_messages(meta, max_turns)
    script = Script(env, prof, meta, messages, config)
    step = drive(env, prof, messages, max_turns, script, meta)
    prof.meta["decisions"] = script.decisions
    return report(step, prof, model, config.label, messages)


def save_tools(tools: list) -> None:
    """The gym's tool schemas, once per run directory: the chat
    template needs them to render a training example."""
    d = os.environ.get("AOG_PROFILE_DIR")
    if not d:
        return
    p = Path(d) / "tools.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(tools))


def make_client():
    return None  # scripted: no model server


def add_args(p: argparse._ActionsContainer) -> None:
    p.add_argument("--z", type=float, default=DEFAULT.z,
                   help="expert: sd from normal that flags")
    p.add_argument("--step-hours", dest="step_hours", type=float,
                   default=DEFAULT.step_hours,
                   help="expert: hours between checks")
    p.add_argument("--keep-alerts", action="store_true",
                   help="expert: do not silence the alert rules")


def from_args(a: argparse.Namespace) -> Expert:
    if not 6 <= a.step_hours <= 168:
        raise ValueError("--step-hours must be in [6, 168]")
    return Expert(z=a.z, step_hours=a.step_hours,
                  silence=not a.keep_alerts)


def main():
    from assetopsgym import AssetOpsGymEnv
    from assetopsgym.rollouts import jobs, run_batch
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--variant", nargs="*", default=[None])
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--max-turns", type=int, default=DEFAULT_LIMIT)
    add_args(p)
    a = p.parse_args()
    cfg = from_args(a)

    def open_env():
        return AssetOpsGymEnv(base_url=a.url,
                              message_timeout_s=300).sync()

    def run_one(env, job):
        return run_episode(env, None, "expert", job.variant,
                           a.max_turns, Profiler(), job.seed, cfg)

    done, errors, wall_s = run_batch(
        jobs(a.variant, a.episodes, a.seed0), a.envs, open_env,
        run_one)
    scores = [d["score"] for d in done if d.get("score") is not None]
    print(json.dumps({
        "agent": cfg.label, "episodes": len(done), "errors": errors,
        "wall_min": round(wall_s / 60, 1),
        "mean_score": round(sum(scores) / len(scores), 3)
        if scores else None}, indent=2))


if __name__ == "__main__":
    main()
