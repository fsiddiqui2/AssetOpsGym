"""Sequential reflection: the tool loop, but a step that changes
the world is critiqued and revised before it runs (T9).

    uv run python -m assetopsgym.reflect_agent \\
      --variant rl_masked_by_blips.base --model Qwen/Qwen2.5-7B-Instruct \\
      --rounds 1

search_agent.py spends extra inference in parallel (K
candidates, one judge). This spends it in sequence: the greedy
step, then up to --rounds critiques, each asking the model to
check the step against the evidence and call the tool(s) again,
the same or better ones. A round that keeps the step, or
answers without a tool call, ends the reflection. Reads go
through unreflected, so --rounds 0 is exactly the tool loop.

Only the final step joins the conversation; the critique
prompts do not, so the context the next turn sees grows as the
tool loop's does. At equal extra requests per decision (rounds
R against width K = R + 1 with its judge), the two agents
compare thinking longer with thinking wider.

Profile: the proposal is an llm.chat span, each critique an
llm.critique span, reflect.decide the wall time per turn.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from openai import OpenAI

from assetopsgym import AssetOpsGymEnv
from assetopsgym.agent import (begin, chat, drive, first_messages,
                               make_client, report, tool_specs)
from assetopsgym.profiling import Profiler
from assetopsgym.verifier import calls_text, candidate, decides, key

NAME = "reflect"  # this agent, in rollouts.py
DEFAULT_LIMIT = 60  # turns, as the tool loop
CRITIQUE = """You are about to carry out: {calls}

Before you do, check it as a senior engineer would:
- Do the sensor data and alerts seen so far actually support it?
- Could it send a technician for a fault the evidence does \
not show, or use the wrong failure code?
- Is it too late, or too early, given how fast things are \
changing?
- Is there a cheaper step (a read, an inspection) that would \
resolve the doubt first?

Then make your final choice by calling the tool(s): the same \
ones if the step holds up, better ones if it does not."""


@dataclass(frozen=True, slots=True)
class Reflect:
    rounds: int = 1  # critiques per decision, at most

    @property
    def label(self) -> str:
        return f"{NAME}_r{self.rounds}"


DEFAULT = Reflect()


def reflect(llm: OpenAI, model: str, messages: list, tools: list,
            msg, rounds: int, prof: Profiler,
            turn: int) -> tuple[object, int, bool]:
    """The step to carry out, the critiques it took and whether
    the step changed."""
    first = key(candidate(msg))
    used = 0
    for _ in range(rounds):
        cand = candidate(msg)
        if not decides(cand):
            break
        ask = {"role": "user",
               "content": CRITIQUE.format(calls=calls_text(cand))}
        revised = chat(llm, model, messages + [ask], tools, prof,
                       "llm.critique", turn)
        used += 1
        if not revised.tool_calls:
            break  # no step given: keep the one we have
        same = key(candidate(revised)) == key(cand)
        msg = revised
        if same:
            break  # it held up
    return msg, used, key(candidate(msg)) != first


def run_episode(env, llm: OpenAI, model: str, variant: str | None,
                max_turns: int, prof: Profiler | None = None,
                seed: int | None = None,
                config: Reflect = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["config"] = asdict(config)
    tools = tool_specs(env)
    messages = first_messages(meta, max_turns)

    def decide(turn: int):
        with prof.span("reflect.decide", turn=turn) as sp:
            msg = chat(llm, model, messages, tools, prof,
                       "llm.chat", turn)
            msg, used, changed = reflect(llm, model, messages,
                                         tools, msg, config.rounds,
                                         prof, turn)
            sp.set(critiques=used, changed=changed)
        return msg

    step = drive(env, prof, messages, max_turns, decide, meta)
    return report(step, prof, model, config.label, messages)


def add_args(p: argparse._ActionsContainer) -> None:
    """The reflection flags, for this CLI and rollouts.py."""
    p.add_argument("--rounds", type=int, default=DEFAULT.rounds,
                   help="reflect: critiques per decision, at most")


def from_args(a: argparse.Namespace) -> Reflect:
    if a.rounds < 0:
        raise ValueError(f"--rounds must be >= 0, got {a.rounds}")
    return Reflect(rounds=a.rounds)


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
