"""The plant's threshold rule with the model as a check (T9).

    uv run python -m assetopsgym.rule_check_agent \\
      --variant cf_incipient_defer.base --model Qwen/Qwen3-8B

The harness runs the threshold rule's routine through the gym's
tools: advance a day, read the new alerts, and for each operator
alarm that names a fault (scenarios.RULE_CODE) propose that
fault's work order. Before anything is filed, the model sees
the alarm, a digest of the last day's sensors against their
pre-shift baseline, and its own earlier decisions, and answers
FILE or WAIT. FILE opens the corrective order (priority 2, as
the rule does); WAIT leaves it, and a later alarm on the same
rule asks again. The rule alone is the score's zero, so this
measures what the model's judgement adds or costs on top of it:
fewer false dispatches when it waits on noise, later repairs
when it waits on a real fault.

Profile: llm.check per question (temperature 0, no tools).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from openai import OpenAI

from assetopsgym import AssetOpsGymEnv
from assetopsgym.agent import begin, call_tool, make_client, report
from assetopsgym.checkin import (Clock, alert_lines, first_json,
                                 update_lines)
from assetopsgym.profiling import Profiler
from assetopsgym.server.scenarios import RULE_CODE

NAME = "rule_check"
DEFAULT_LIMIT = 200  # check-ins, past any 60-day horizon at 24 h
ANSWER_TOKENS = 300
SYSTEM = """You are the reliability engineer on call for a \
chilled-water plant. The plant's alarm rule has proposed a \
corrective work order. Decide whether to file it now.

File when the sensors show a real, developing fault that matches \
the alarm: a sustained shift from normal in the sensors the alarm \
is about. Wait when it looks like noise, a brief blip, or \
something that has already recovered. A technician visit costs \
money; an unplanned chiller trip costs far more.

Reply with one JSON object and nothing else: \
{"decision": "FILE" or "WAIT", "reason": "<one sentence>"}"""
ASK = """Day {day:.0f} of the shift.

Alarm(s) proposing {code}:
{alarms}

Sensors, last {hours:g} h against the 14 days before the shift:
{sensors}

Work-order updates since the last check:
{updates}

Your earlier decisions:
{log}"""


@dataclass(frozen=True, slots=True)
class RuleCheck:
    check_hours: float = 24.0  # the rule's daily check

    @property
    def label(self) -> str:
        return f"{NAME}_{self.check_hours:g}h"


DEFAULT = RuleCheck()


def ask(llm: OpenAI, model: str, prompt: str, prof: Profiler,
        turn: int) -> tuple[bool, str]:
    """The model's FILE/WAIT; an unreadable reply files, as the
    rule would."""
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
    decision = str(d.get("decision", "")).upper() or (
        "WAIT" if "WAIT" in text.upper() else "FILE")
    return decision != "WAIT", str(d.get("reason", text))[:300]


def run_episode(env, llm: OpenAI, model: str, variant: str | None,
                max_turns: int, prof: Profiler | None = None,
                seed: int | None = None,
                config: RuleCheck = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["config"] = asdict(config)
    clock = Clock.start(env, prof, meta)
    filed: set[str] = set()
    log: list[str] = []
    transcript: list[dict] = []
    step, asked = None, 0
    prof.meta["stopped"] = "turn limit"
    for _ in range(max_turns):
        before = clock.now
        step, data = clock.advance(config.check_hours)
        if step.done:
            prof.meta["stopped"] = None
            break
        by_code: dict[str, list[dict]] = {}
        new = clock.alerts(before, data)
        for a in new:
            code = RULE_CODE.get(a.get("rule"))
            if (a.get("kind") == "operator_alarm" and code
                    and code not in filed):
                by_code.setdefault(code, []).append(a)
        if not by_code:
            continue
        sensors = clock.recent(config.check_hours)
        for code, alarms in by_code.items():
            prompt = ASK.format(
                day=clock.day(), code=code, alarms=alert_lines(alarms),
                hours=config.check_hours, sensors=sensors,
                updates=update_lines(data.get("work_order_updates",
                                              [])),
                log="\n".join(log[-8:]) or "- none")
            file_it, reason = ask(llm, model, prompt, prof, asked)
            asked += 1
            transcript.append({"role": "check", "prompt": prompt,
                               "file": file_it, "reason": reason})
            log.append(f"- day {clock.day():.0f}: "
                       f"{'FILED' if file_it else 'WAITED on'} {code}"
                       f" ({reason[:120]})")
            if file_it:
                call_tool(env, prof, "create_work_order", {
                    "description": f"{code} per operator alarm",
                    "failure_code": code, "priority": 2,
                    "notes": reason})
                filed.add(code)
    if step is None or not step.done:
        step = call_tool(env, prof, "finish", {})
    return report(step, prof, model, config.label, transcript)


def add_args(p: argparse._ActionsContainer) -> None:
    p.add_argument("--check-hours", type=float,
                   default=DEFAULT.check_hours,
                   help="rule_check: hours between checks")


def from_args(a: argparse.Namespace) -> RuleCheck:
    if not 0.25 <= a.check_hours <= 168:
        raise ValueError("--check-hours must be in [0.25, 168]")
    return RuleCheck(check_hours=a.check_hours)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--variant", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--max-turns", type=int, default=DEFAULT_LIMIT)
    p.add_argument("--seed", type=int, default=None)
    add_args(p)
    a = p.parse_args()
    with AssetOpsGymEnv(base_url=a.url,
                        message_timeout_s=300).sync() as env:
        out = run_episode(env, make_client(), a.model, a.variant,
                          a.max_turns, seed=a.seed,
                          config=from_args(a))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
