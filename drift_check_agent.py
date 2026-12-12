"""Act on sensor drift, not alarms, with the model as a check (T9).

    uv run python -m assetopsgym.drift_check_agent \\
      --variant rl_fast.base --model Qwen/Qwen3-8B

Why: on the dev seeds the operator alarm came 4-10 days after the
fault's own sensor had left its normal range, and in rl_fast and
rl_masked_by_blips on the very day the chiller tripped, so no
alarm-driven agent (rule_check, the threshold rule) can save
those. A scripted version of this policy on the pure simulator
(dev seeds 1000-1009, all 38 suite variants) scored 0.92 against
the threshold rule's 0.14.

The harness advances the clock (--drift-step-hours) and reads
the last day's readings of each fault's sensor through the
history tool, and scores its shift from the 14 days before the
shift as (median now - median then) / sd then, over the ticks the
chiller ran (z). The median, not sensor_stats' mean: a
chattering sensor's spikes move the mean (on the simulator the
mean flagged every healthy_chatter variant) but not the median.

    Condenser Water Flow down                -> CH-CWFLOW
    Liquid Refrigerant Evaporator Temp down  -> CH-REFLEAK
    Chiller Efficiency up                    -> CH-COMPWEAR

When one passes --z for a code not filed yet, the harness also
projects the days to a trip from the z's growth over the last
checks (linear, so on the late side: these faults speed up) and
compares it with the days left in the shift. The model sees that,
the full sensor digest and its earlier decisions, and answers
FILE or WAIT, URGENT (priority 2) or PLANNED (priority 4: the
fault cannot fail before the shift ends, so a rushed visit is a
false dispatch). An unreadable reply takes the harness's own
call. --decide rule skips the model (the scripted policy, for
the ablation); --alarms also proposes orders on operator alarms,
as rule_check does (off by default: on the dev seeds following
the alarms cost the chattering-sensor scenarios a false visit).

Profile: llm.check per question (temperature 0, no tools).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from statistics import median, pstdev

from openai import OpenAI

from assetopsgym import AssetOpsGymEnv
from assetopsgym.agent import (begin, call_tool, make_client, report,
                               tool_data)
from assetopsgym.checkin import (HISTORY_DAYS, Clock, _iso,
                                 alert_lines, first_json, parse_time,
                                 sensor_lines, stats, update_lines)
from assetopsgym.profiling import Profiler
from assetopsgym.server.scenarios import RULE_CODE

NAME = "drift_check"
DEFAULT_LIMIT = 400  # check-ins, past a 60-day horizon at 6 h
ANSWER_TOKENS = 300
P = "Chiller 6 "
# (sensor, direction a fault moves it, the fault's code)
WATCH = (
    (P + "Condenser Water Flow", -1, "CH-CWFLOW"),
    (P + "Liquid Refrigerant Evaporator Temperature", -1, "CH-REFLEAK"),
    (P + "Chiller Efficiency", +1, "CH-COMPWEAR"),
)
# z at which each fault's sensor stands when the chiller trips,
# read off the dev-seed runs; only the projection uses it
TRIP_Z = {"CH-CWFLOW": 12.0, "CH-REFLEAK": 7.0, "CH-COMPWEAR": 4.5}
RATE_CHECKS = 3  # checks back for the growth rate
SYSTEM = """You are the reliability engineer on call for a \
chilled-water plant. The monitoring harness flags a sensor that \
has moved well away from its normal range in the direction of a \
known fault, and proposes a corrective work order for that fault. \
Decide whether to file it now, and how urgently.

FILE when the flagged sensor shows a real, developing fault: a \
sustained shift that holds or keeps growing across checks. WAIT \
when it looks like noise or a one-off jump that is already \
coming back. URGENT (priority 2) when the fault can trip the \
chiller before the shift ends; PLANNED (priority 4) when the \
projected trip is after the shift ends: an urgent visit for a \
fault that cannot fail yet counts as a false dispatch. A \
technician visit costs money; an unplanned chiller trip costs \
far more.

Reply with one JSON object and nothing else: \
{"decision": "FILE" or "WAIT", "urgency": "URGENT" or "PLANNED", \
"reason": "<one sentence>"}"""
ASK = """Day {day:.1f} of the shift; {left:.1f} days left.

Flagged: {sensor} is {z:+.1f} sd from normal in the direction of \
{code}.
Its last checks (sd from normal, oldest first): {trend}
Growth: {rate} sd/day. Projected trip: {proj}. The harness \
suggests {suggest}.

All sensors, last {hours:g} h mean against the 14 days before the \
shift (means: a chattering sensor's spikes show here, not in the \
flagged median):
{sensors}

Alerts since the last check:
{alerts}

Work-order updates since the last check:
{updates}

Your earlier decisions:
{log}"""


@dataclass(frozen=True, slots=True)
class DriftCheck:
    z: float = 3.0  # sd from normal that flags a fault's sensor
    step_hours: float = 24.0  # hours between checks
    decide: str = "llm"  # llm | rule
    alarms: bool = False  # also propose orders on operator alarms

    @property
    def label(self) -> str:
        return (f"{NAME}_z{self.z:g}_{self.step_hours:g}h_{self.decide}"
                + ("_alarms" if self.alarms else ""))


DEFAULT = DriftCheck()


RUN = P + "Run Status"
HISTORY_LIMIT = 200  # rows per history call: a day is 96


def readings(env, prof: Profiler, site: str, asset: str,
             start: datetime, end: datetime) -> dict[str, list]:
    """The watched sensors' values over [start, end) on the ticks
    the chiller ran, a day per history call."""
    out: dict[str, list] = {n: [] for n, _, _ in WATCH}
    t = start
    while t < end:
        stop = min(end, t + timedelta(days=1))
        step = call_tool(env, prof, "history", {
            "site_name": site, "asset_id": asset,
            "start": _iso(t), "end": _iso(stop),
            "sensors": [n for n, _, _ in WATCH] + [RUN],
            "limit": HISTORY_LIMIT})
        if step.observation.error is not None:
            # a dead sensor feed must not read as a healthy chiller:
            # fail the episode (rollouts records it) rather than
            # score a run that never saw the sensors
            raise RuntimeError(
                f"history failed: {step.observation.error}")
        data = tool_data(step.observation)
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"history failed: {data['error']}")
        rows = data.get("observations", []) if isinstance(
            data, dict) else []
        for r in rows:
            if (r.get(RUN) or 0) < 0.5:
                continue
            for n in out:
                if r.get(n) is not None:
                    out[n].append(float(r[n]))
        t = stop
    return out


def baseline(vals: dict[str, list]) -> dict[str, tuple[float, float]]:
    """(median, sd) per watched sensor."""
    return {n: (median(xs), pstdev(xs)) for n, xs in vals.items()
            if len(xs) > 1 and pstdev(xs) > 0}


def zscores(base: dict, now: dict[str, list]) -> dict[str, float]:
    """Each watched sensor's shift, signed so a fault is positive;
    none for a sensor with too few running ticks (8: two hours)."""
    out = {}
    for name, sign, _ in WATCH:
        b, xs = base.get(name), now.get(name, [])
        if b is not None and len(xs) >= 8:
            out[name] = sign * (median(xs) - b[0]) / b[1]
    return out


def projection(code: str, zs: list[float], step_hours: float,
               left_days: float) -> tuple[float | None, float | None,
                                          bool]:
    """(sd/day, days to a trip, urgent). Linear on the last few
    checks; no growth reads as urgent, the safe side."""
    k = min(RATE_CHECKS, len(zs) - 1)
    if k < 1:
        return None, None, True
    rate = (zs[-1] - zs[-1 - k]) / (k * step_hours / 24)
    if rate <= 0:
        return rate, None, True
    days = max(0.0, (TRIP_Z[code] - zs[-1]) / rate)
    return rate, days, days <= left_days


def ask(llm: OpenAI, model: str, prompt: str, prof: Profiler,
        turn: int, urgent: bool) -> tuple[bool, bool, str]:
    """(file, urgent, reason). An unreadable reply takes the
    harness's own call: file, at its urgency."""
    with prof.span("llm.check", turn=turn) as sp:
        r = llm.chat.completions.create(
            model=model, temperature=0.0, max_tokens=ANSWER_TOKENS,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}])
        if r.usage:
            sp.set(prompt_tokens=r.usage.prompt_tokens,
                   completion_tokens=r.usage.completion_tokens)
    text = r.choices[0].message.content or ""
    d = first_json(text)
    decision = str(d.get("decision", "")).upper()
    urgency = str(d.get("urgency", "")).upper()
    file_it = decision != "WAIT" if decision else "WAIT" not in text.upper()
    if urgency in ("URGENT", "PLANNED"):
        urgent = urgency == "URGENT"
    return file_it, urgent, str(d.get("reason", text))[:300]


def run_episode(env, llm: OpenAI | None, model: str,
                variant: str | None, max_turns: int,
                prof: Profiler | None = None, seed: int | None = None,
                config: DriftCheck = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["config"] = asdict(config)
    clock = Clock.start(env, prof, meta)
    end = (parse_time(meta["shift_end"]) if meta.get("shift_end")
           else clock.start_time + timedelta(days=60))
    base = baseline(readings(
        env, prof, clock.site, clock.asset,
        clock.now - timedelta(days=HISTORY_DAYS), clock.now))
    filed: set[str] = set()
    history: dict[str, list[float]] = {n: [] for n, _, _ in WATCH}
    log: list[str] = []
    transcript: list[dict] = []
    step, asked = None, 0
    prof.meta["stopped"] = "turn limit"
    for _ in range(max_turns):
        before = clock.now
        step, data = clock.advance(config.step_hours)
        if step.done:
            prof.meta["stopped"] = None
            break
        zs = zscores(base, readings(env, prof, clock.site, clock.asset,
                                    clock.now - timedelta(hours=24),
                                    clock.now))
        for name, z in zs.items():
            history[name].append(z)
        new = clock.alerts(before, data)
        left = (end - clock.now).total_seconds() / 86400
        # (code, sensor or None, z) the harness proposes this check
        proposals = []
        for name, _, code in WATCH:
            if code not in filed and zs.get(name, 0.0) >= config.z:
                proposals.append((code, name, zs[name]))
        if config.alarms:
            for a in new:
                code = RULE_CODE.get(a.get("rule"))
                if (a.get("kind") == "operator_alarm" and code
                        and code not in filed
                        and code not in {p[0] for p in proposals}):
                    proposals.append((code, None, None))
        if not proposals:
            continue
        digest = (sensor_lines(clock.base, stats(
            env, prof, clock.site, clock.asset,
            clock.now - timedelta(hours=24), clock.now))
            if config.decide == "llm" else "")
        for code, name, z in proposals:
            zs_hist = history[name] if name else []
            rate, days, urgent = (projection(code, zs_hist,
                                             config.step_hours, left)
                                  if name else (None, None, True))
            if config.decide == "rule":
                file_it, reason = True, "drift rule"
            else:
                prompt = ASK.format(
                    day=clock.day(), left=left,
                    sensor=name or "(operator alarm)",
                    z=z if z is not None else 0.0, code=code,
                    trend=", ".join(f"{x:+.1f}"
                                    for x in zs_hist[-6:]) or "n/a",
                    rate="n/a" if rate is None else f"{rate:+.2f}",
                    proj=("no growth measured yet" if days is None
                          else f"in about {days:.1f} days"),
                    suggest=("FILE, URGENT" if urgent
                             else "FILE, PLANNED"),
                    hours=24, sensors=digest,
                    alerts=alert_lines(new),
                    updates=update_lines(
                        data.get("work_order_updates", [])),
                    log="\n".join(log[-8:]) or "- none")
                file_it, urgent, reason = ask(llm, model, prompt, prof,
                                              asked, urgent)
                asked += 1
                transcript.append({"role": "check", "prompt": prompt,
                                   "file": file_it, "urgent": urgent,
                                   "reason": reason})
            log.append(f"- day {clock.day():.1f}: "
                       + (f"FILED {code} "
                          f"{'URGENT' if urgent else 'PLANNED'}"
                          if file_it else f"WAITED on {code}")
                       + f" ({reason[:120]})")
            if file_it:
                call_tool(env, prof, "create_work_order", {
                    "description": f"{code} per sensor drift",
                    "failure_code": code,
                    "priority": 2 if urgent else 4,
                    "notes": reason})
                filed.add(code)
    if step is None or not step.done:
        step = call_tool(env, prof, "finish", {})
    if config.decide == "rule":
        transcript = [{"role": "log", "content": "\n".join(log)}]
    return report(step, prof, model, config.label, transcript)


def add_args(p: argparse._ActionsContainer) -> None:
    p.add_argument("--z", type=float, default=DEFAULT.z,
                   help="drift_check: sd from normal that flags")
    p.add_argument("--drift-step-hours", dest="drift_step_hours",
                   type=float, default=DEFAULT.step_hours,
                   help="drift_check: hours between checks")
    p.add_argument("--decide", choices=("llm", "rule"),
                   default=DEFAULT.decide,
                   help="drift_check: model check or the rule alone")
    p.add_argument("--alarms", action="store_true",
                   help="drift_check: also act on operator alarms")


def from_args(a: argparse.Namespace) -> DriftCheck:
    if not 0.5 <= a.z <= 20:
        raise ValueError("--z must be in [0.5, 20]")
    hours = getattr(a, "drift_step_hours", DEFAULT.step_hours)
    if not 1 <= hours <= 168:
        raise ValueError("--drift-step-hours must be in [1, 168]")
    return DriftCheck(z=a.z, step_hours=hours, decide=a.decide,
                      alarms=a.alarms)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--variant", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--max-turns", type=int, default=DEFAULT_LIMIT)
    p.add_argument("--seed", type=int, default=None)
    add_args(p)
    a = p.parse_args()
    cfg = from_args(a)
    with AssetOpsGymEnv(base_url=a.url,
                        message_timeout_s=300).sync() as env:
        out = run_episode(env, None if cfg.decide == "rule"
                          else make_client(), a.model, a.variant,
                          a.max_turns, seed=a.seed, config=cfg)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
