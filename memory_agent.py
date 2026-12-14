"""Bounded memory: the tool loop, but the model sees only its last
--window turns plus running notes on the rest (T9).

    uv run python -m assetopsgym.memory_agent \\
      --variant rl_masked_by_blips.base --model Qwen/Qwen2.5-7B-Instruct \\
      --window 8

The tool loop resends the whole conversation every turn, so
its prompt grows with every turn (quadratic tokens over an
episode) until a small model's context is full and the episode
stops early. Here, once more than --window turns have piled
up, the oldest ones (all but the newest window/2) are folded
into notes: one extra request, at temperature 0 and without
tools, that rewrites the notes from the old notes and the
folded turns. The model then sees the system prompt, the
opening message with the notes, and the turns kept verbatim.
A turn is an assistant message with its tool results, so a
tool result never loses the call it answers.

The notes are the model's own summary of what it saw: nothing
from the simulator that the agent did not read.

Profile: llm.chat per turn as the tool loop, llm.notes per
fold. The saved transcript is the full conversation followed by
every version of the notes (role "notes").
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from openai import OpenAI

from assetopsgym import AssetOpsGymEnv
from assetopsgym.agent import (START, begin, chat, drive,
                               first_messages, make_client, report,
                               tool_specs)
from assetopsgym.profiling import Profiler

NAME = "memory"  # this agent, in rollouts.py
DEFAULT_LIMIT = 60  # turns, as the tool loop
HEAD = 2  # system prompt and opening message, always sent
NOTES_TOKENS = 700
MAX_RESULT_CHARS = 800  # of each tool result, for the notes
NOTES_SYSTEM = ("You keep the shift log for an engineer running a "
                "chiller. Be factual and brief.")
NOTES_ASK = """Your log so far:
{notes}

What happened since (oldest first):
{events}

Rewrite the log so the engineer can carry on without the turns \
above. Keep: the current simulated time; sensor readings and \
trends with numbers and dates; alerts seen, acknowledged or \
suppressed; work orders filed or changed (ids, failure codes, \
status); inspections and their findings; current hypotheses; \
what to check next. Under {chars} characters. Reply with the \
log only."""
NOTES_INTRO = ("Your log from earlier in this shift (older turns "
               "are no longer shown):\n")


@dataclass(frozen=True, slots=True)
class Memory:
    window: int = 8  # turns kept verbatim before a fold
    notes_chars: int = 2000

    @property
    def label(self) -> str:
        return f"{NAME}_w{self.window}"


DEFAULT = Memory()


def turns(messages: list[dict]) -> list[list[dict]]:
    """The messages after the head, one list per turn: an
    assistant message and what follows it until the next one."""
    out: list[list[dict]] = []
    for m in messages[HEAD:]:
        if m["role"] == "assistant" or not out:
            out.append([])
        out[-1].append(m)
    return out


def events(folded: list[list[dict]]) -> str:
    """The folded turns as plain text for the notes request."""
    lines = []
    for turn in folded:
        for m in turn:
            if m["role"] == "assistant":
                calls = "; ".join(
                    f"{c['function']['name']}"
                    f"({c['function'].get('arguments') or ''})"
                    for c in m.get("tool_calls") or [])
                said = (m.get("content") or "").strip()
                lines.append("You: " + "; ".join(
                    x for x in (said, calls) if x))
            elif m["role"] == "tool":
                text = str(m.get("content", ""))
                lines.append("Result: " + text[:MAX_RESULT_CHARS])
    return "\n".join(lines)


def prompt(messages: list[dict], notes: str,
           kept: list[list[dict]]) -> list[dict]:
    head = list(messages[:HEAD])
    if notes:
        head[1] = {"role": "user",
                   "content": START + "\n\n" + NOTES_INTRO + notes}
    return head + [m for turn in kept for m in turn]


def rewrite(llm: OpenAI, model: str, notes: str,
            folded: list[list[dict]], chars: int, prof: Profiler,
            turn: int) -> str:
    ask = NOTES_ASK.format(notes=notes or "(empty)",
                           events=events(folded), chars=chars)
    with prof.span("llm.notes", turn=turn,
                   folded=len(folded)) as sp:
        r = llm.chat.completions.create(
            model=model, temperature=0.0, max_tokens=NOTES_TOKENS,
            messages=[{"role": "system", "content": NOTES_SYSTEM},
                      {"role": "user", "content": ask}])
        if r.usage:
            sp.set(prompt_tokens=r.usage.prompt_tokens,
                   completion_tokens=r.usage.completion_tokens)
    return (r.choices[0].message.content or "").strip()[:chars]


def run_episode(env, llm: OpenAI, model: str, variant: str | None,
                max_turns: int, prof: Profiler | None = None,
                seed: int | None = None,
                config: Memory = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["config"] = asdict(config)
    tools = tool_specs(env)
    messages = first_messages(meta, max_turns)
    notes, folded_upto, log = "", 0, []

    def decide(turn: int):
        nonlocal notes, folded_upto
        done = turns(messages)
        if len(done) - folded_upto > config.window:
            keep_from = len(done) - config.window // 2
            notes = rewrite(llm, model, notes,
                            done[folded_upto:keep_from],
                            config.notes_chars, prof, turn)
            folded_upto = keep_from
            log.append({"role": "notes", "turn": turn,
                        "content": notes})
        sent = prompt(messages, notes, done[folded_upto:])
        return chat(llm, model, sent, tools, prof, "llm.chat",
                    turn)

    step = drive(env, prof, messages, max_turns, decide, meta)
    return report(step, prof, model, config.label, messages + log)


def add_args(p: argparse._ActionsContainer) -> None:
    """The memory flags, for this CLI and rollouts.py."""
    p.add_argument("--window", type=int, default=DEFAULT.window,
                   help="memory: turns kept verbatim before a fold")


def from_args(a: argparse.Namespace) -> Memory:
    if a.window < 2:
        raise ValueError(f"--window must be >= 2, got {a.window}")
    return Memory(window=a.window)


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
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
