"""Pick one of K candidate next steps for search_agent.py.

A candidate is one sampled assistant message: its tool calls
and its prose. Two ways to pick:

- vote: self-consistency. Candidates agree when their calls
  match (see `key`); the largest group wins, ties go to the
  earliest candidate (the greedy one, under the decisions
  gate). No extra LLM call.
- judge: the same model at temperature 0 reads the episode so
  far plus the numbered candidates and answers with a number.
  The conversation and tools go out unchanged, with the
  candidates as one more user turn, so a server with prefix
  caching (vLLM) prefills only that turn. A reply without a
  usable number falls back to vote (recorded on the span).

Both see only what the agent saw: the conversation. Nothing
here reads the simulator (hidden fault, future telemetry,
failure date), so a better score is not leakage.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from assetopsgym.profiling import Profiler

# Tools that only read; every other declared tool changes the
# world (a work order, an alert, the clock, the episode's end)
# and is a decision. A tool added to openenv.yaml is a
# decision until listed here (tests/test_search_agent.py
# checks this set against declared_tools).
READS = frozenset({
    "current_time", "list_alerts", "sites", "asset_ids",
    "asset_detail", "assets", "installed_sensors",
    "measured_sensors", "stream_extent", "history",
    "latest_reading", "sensor_stats", "sensor_coverage",
    "list_workorders", "get_workorder", "get_failure_codes"})
# Decisions not worth a second candidate: cheap and changing
# nothing that matters (an acknowledgement costs 0.005). The
# smoke run spent 7 of its 8 searches on these.
CHEAP = frozenset({"acknowledge_alert"})
JUDGE_TOKENS = 512  # room for a short rationale or a <think>
MAX_REASON_CHARS = 600  # of each candidate's prose, for the judge
JUDGE = """{k} engineers on your shift each proposed the next \
step. Pick the one to carry out. Prefer the step that:
- the sensor data and alerts seen so far actually support;
- does not send a technician for a fault the evidence does \
not show;
- leaves enough time to act before a likely trip;
- resolves the uncertainty that matters, at low cost;
- the crew can actually carry out.

{listing}

Reply with the number of the best step only."""


@dataclass(frozen=True, slots=True)
class Call:
    name: str
    arguments: str  # JSON with sorted keys, for comparison


@dataclass(frozen=True, slots=True)
class Candidate:
    message: Any  # the SDK's ChatCompletionMessage
    calls: tuple[Call, ...]
    text: str  # the model's prose, "" if none


def canonical(arguments: str | None) -> str:
    try:
        return json.dumps(json.loads(arguments or "{}"),
                          sort_keys=True)
    except ValueError:
        return arguments or ""


def candidate(message) -> Candidate:
    calls = tuple(Call(tc.function.name,
                       canonical(tc.function.arguments))
                  for tc in message.tool_calls or ())
    return Candidate(message, calls, message.content or "")


def decides(c: Candidate) -> bool:
    """True if any of its calls changes the world in a way
    worth searching."""
    return any(x.name not in READS | CHEAP for x in c.calls)


def key(c: Candidate) -> tuple:
    """What a vote compares: a read by name only (which data
    to look at), a decision by name and arguments (which
    failure code, how many hours)."""
    return tuple((x.name, None if x.name in READS
                  else x.arguments) for x in c.calls)


def distinct(cands: list[Candidate]) -> int:
    return len({key(c) for c in cands})


def vote(cands: list[Candidate]) -> int:
    keys = [key(c) for c in cands]
    counts = Counter(keys)
    top = max(counts.values())
    return next(i for i, k in enumerate(keys) if counts[k] == top)


def calls_text(c: Candidate) -> str:
    return "; ".join(f"{x.name}({x.arguments})"
                     for x in c.calls) or "no tool call"


def listing(cands: list[Candidate]) -> str:
    rows = []
    for i, c in enumerate(cands, 1):
        calls = calls_text(c)
        why = c.text.strip()[:MAX_REASON_CHARS]
        rows.append(f"Step {i}: {calls}"
                    + (f"\n  Reasoning: {why}" if why else ""))
    return "\n".join(rows)


def parse_choice(text: str, k: int) -> int | None:
    """The 0-based index the judge named, or None."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for m in re.finditer(r"\d+", text):
        n = int(m.group())
        if 1 <= n <= k:
            return n - 1
    return None


def judge(llm, model: str, messages: list, tools: list,
          cands: list[Candidate], prof: Profiler,
          turn: int) -> int:
    ask = {"role": "user", "content": JUDGE.format(
        k=len(cands), listing=listing(cands))}
    with prof.span("llm.judge", turn=turn, k=len(cands)) as sp:
        r = llm.chat.completions.create(
            model=model, messages=messages + [ask], tools=tools,
            tool_choice="none", temperature=0.0,
            max_tokens=JUDGE_TOKENS)
        if r.usage:
            sp.set(prompt_tokens=r.usage.prompt_tokens,
                   completion_tokens=r.usage.completion_tokens)
        pick = parse_choice(r.choices[0].message.content or "",
                            len(cands))
        sp.set(pick=pick, fallback=pick is None)
    return vote(cands) if pick is None else pick
