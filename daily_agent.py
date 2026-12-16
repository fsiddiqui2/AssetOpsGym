"""Daily check-ins: the harness drives the clock, the model decides
(T9).

    uv run python -m assetopsgym.daily_agent \\
      --variant rl_fast.base --model Qwen/Qwen3-8B --calls 4

The zero-shot tool loop left the clock to the model, and the
model mostly never moved it: 59% of its calls re-read
sensor_stats, none filed a work order, and episodes ended on the
turn limit or a full context. Here the harness advances
--step-hours at a time and wakes the model with a fresh, short
prompt: the day, a digest of the sensors against their
pre-shift baseline, the alarms and work-order updates since the
last check-in, and a one-line log of its own earlier decisions.
The model may then make up to --calls tool calls: reads to look
closer, and work-order actions (create, investigate, escalate,
defer, update, cancel, assign). A reply without a tool call
ends the check-in (waiting). advance_time, finish and the alert
bookkeeping (acknowledge, suppress) are not offered.

Every check-in is a new conversation, so the prompt stays a few
thousand tokens whatever the day, and nothing fills the context.

Profile: llm.chat per request, as the tool loop.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from openai import OpenAI

from assetopsgym import AssetOpsGymEnv
from assetopsgym.agent import (begin, call_tool, chat, make_client,
                               report, run_calls, tool_specs)
from assetopsgym.checkin import (Clock, alert_lines, update_lines)
from assetopsgym.profiling import Profiler

NAME = "daily"
DEFAULT_LIMIT = 200  # check-ins, past any 60-day horizon at 24 h
READS = ("sensor_stats", "history", "latest_reading", "list_alerts",
         "list_workorders", "get_workorder", "get_failure_codes")
ACTS = ("create_work_order", "investigate", "escalate", "defer",
        "update_workorder", "cancel_workorder", "assign_technician")
GUIDE = """In this mode the clock is run for you: you are woken \
once per check-in with a summary, and simulated time moves on by \
itself after you reply. You do not need advance_time, finish or \
to acknowledge alerts.

At each check-in: look at the summary, read more only if it \
helps, then act or wait. Act (create_work_order with the failure \
code, or investigate one subsystem if unsure which part) when \
the data show a sustained, developing fault; an operator alarm \
backed by a clear shift from normal is strong evidence. Waiting \
is right when everything is near normal or a change is a brief \
blip. When you are done, reply in one short sentence saying what \
you decided and why, without calling a tool."""
CHECKIN = """Check-in: day {day:.1f} of the shift (simulated time \
{now}).

Sensors, last {hours:g} h against the 14 days before the shift \
(largest change first):
{sensors}

Alerts since the last check-in:
{alerts}

Work-order updates since the last check-in:
{updates}

Your log so far:
{log}"""


@dataclass(frozen=True, slots=True)
class Daily:
    step_hours: float = 24.0
    calls: int = 4  # tool calls per check-in

    @property
    def label(self) -> str:
        return f"{NAME}_{self.step_hours:g}h_c{self.calls}"


DEFAULT = Daily()


def offered(env) -> list[dict]:
    return [t for t in tool_specs(env)
            if t["function"]["name"] in READS + ACTS]


def checkin(env, llm: OpenAI, model: str, prof: Profiler,
            system: str, prompt: str, tools: list[dict],
            calls: int, turn: int) -> tuple[list[dict], str, object]:
    """One check-in: up to `calls` tool calls, then a closing reply.
    Returns the conversation, a one-line summary of what was
    done, and the last step (None if no tool ran)."""
    names = {t["function"]["name"] for t in tools}
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": prompt}]
    did, step, used = [], None, 0
    while used < calls:
        msg = chat(llm, model, messages, tools, prof, "llm.chat",
                   turn)
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            break
        ok = [tc for tc in msg.tool_calls[:calls - used]
              if tc.function.name in names]
        for tc in msg.tool_calls:
            if tc not in ok:  # not offered here, or over budget
                messages.append({"role": "tool",
                                 "tool_call_id": tc.id,
                                 "content": json.dumps({"error":
                                     "not available at a check-in"})})
        if not ok:
            break
        step = run_calls(env, prof, ok, messages)
        used += len(ok)
        did += [f"{tc.function.name}({tc.function.arguments})"
                for tc in ok if tc.function.name in ACTS]
        if step is not None and step.done:
            break
    said = next((m.get("content") for m in reversed(messages)
                 if m["role"] == "assistant" and m.get("content")), "")
    summary = "; ".join(did) if did else "waited"
    if said:
        summary += f" ({said.strip()[:150]})"
    return messages, summary, step


def run_episode(env, llm: OpenAI, model: str, variant: str | None,
                max_turns: int, prof: Profiler | None = None,
                seed: int | None = None,
                config: Daily = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["config"] = asdict(config)
    clock = Clock.start(env, prof, meta)
    system = meta["instruction"] + "\n\n" + GUIDE
    tools = offered(env)
    log: list[str] = []
    transcript: list[dict] = []
    alerts, updates = "- none (shift start)", "- none"
    step = None
    prof.meta["stopped"] = "turn limit"
    for turn in range(max_turns):
        prompt = CHECKIN.format(
            day=clock.day(), now=clock.now.isoformat(),
            hours=config.step_hours,
            sensors=clock.recent(config.step_hours), alerts=alerts,
            updates=updates, log="\n".join(log[-10:]) or "- none")
        messages, summary, s = checkin(
            env, llm, model, prof, system, prompt, tools,
            config.calls, turn)
        transcript += messages[1:]
        log.append(f"- day {clock.day():.0f}: {summary}")
        if s is not None and s.done:
            step, prof.meta["stopped"] = s, None
            break
        before = clock.now
        step, data = clock.advance(config.step_hours)
        if step.done:
            prof.meta["stopped"] = None
            break
        new = clock.alerts(before, data)
        alerts = alert_lines(new)
        updates = update_lines(data.get("work_order_updates", []))
    if step is None or not step.done:
        step = call_tool(env, prof, "finish", {})
    return report(step, prof, model, config.label, transcript)


def add_args(p: argparse._ActionsContainer) -> None:
    p.add_argument("--step-hours", type=float,
                   default=DEFAULT.step_hours,
                   help="daily: simulated hours between check-ins")
    p.add_argument("--calls", type=int, default=DEFAULT.calls,
                   help="daily: tool calls per check-in")


def from_args(a: argparse.Namespace) -> Daily:
    if not 0.25 <= a.step_hours <= 168:
        raise ValueError("--step-hours must be in [0.25, 168]")
    if a.calls < 1:
        raise ValueError("--calls must be >= 1")
    return Daily(step_hours=a.step_hours, calls=a.calls)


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
