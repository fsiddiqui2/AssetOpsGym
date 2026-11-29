"""Parallel best-of-K search: the tool loop, but each step is
picked from K sampled candidates (T9, inference-time search).

    uv run python -m assetopsgym.search_agent \\
      --variant rl_masked_by_blips.base --model Qwen/Qwen2.5-7B-Instruct \\
      --width 4 --gate decisions --select judge

rollouts.py parallelises independent episodes (more
throughput). This spends more inference on the same decision:
at a turn, K candidate assistant messages are sampled
concurrently from the same conversation, verifier.py picks
one, and only that one's tool calls reach env.step(). The
other K-1 are dropped; the environment never sees them.

Gate (when to search):
- decisions: the greedy step (temperature 0, the tool loop's
  own) first; only if it calls a tool that changes the world
  (a work order, an alert, advance_time, finish) are K-1 more
  sampled at --temperature. Reads go through unsearched, so
  width 1, or a read-only turn, is exactly the tool loop.
- always: K samples at --temperature on every turn. With
  width 1 this is the single-sample baseline at the same
  temperature, to tell the effect of search from that of
  sampling.

Profile: each candidate is an llm.sample span and the judge an
llm.judge span, so llm_s sums request-seconds over concurrent
requests (it can exceed wall time); search.decide spans are
the wall time per turn. The config is in profile meta
`search`, and the agent name in summaries is Search.label.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import StrEnum

from openai import BadRequestError, OpenAI

from assetopsgym import AssetOpsGymEnv
from assetopsgym.agent import (GUIDE, NUDGE, begin, call_tool,
                               make_client, report, run_calls,
                               tool_specs)
from assetopsgym.profiling import Profiler
from assetopsgym.verifier import (Candidate, candidate, decides,
                                  distinct, judge, vote)

NAME = "search"  # this agent, in rollouts.py
DEFAULT_LIMIT = 60  # turns, as the tool loop


class Gate(StrEnum):
    DECISIONS = "decisions"
    ALWAYS = "always"


class Select(StrEnum):
    JUDGE = "judge"
    VOTE = "vote"


@dataclass(frozen=True, slots=True)
class Search:
    width: int = 4  # candidates per searched turn (K)
    gate: Gate = Gate.DECISIONS
    select: Select = Select.JUDGE
    temperature: float = 0.7  # of the sampled candidates
    parallel: bool = True  # False: one request after another

    @property
    def label(self) -> str:
        seq = "" if self.parallel else "_seq"
        return (f"{NAME}_k{self.width}_{self.gate}_{self.select}"
                f"_t{self.temperature:g}{seq}")


DEFAULT = Search()


def sample(llm: OpenAI, model: str, messages: list, tools: list,
           temperature: float, prof: Profiler, turn: int,
           index: int) -> Candidate:
    with prof.span("llm.sample", turn=turn, candidate=index,
                   temperature=temperature) as sp:
        r = llm.chat.completions.create(
            model=model, messages=messages, tools=tools,
            temperature=temperature)
        if r.usage:
            sp.set(prompt_tokens=r.usage.prompt_tokens,
                   completion_tokens=r.usage.completion_tokens)
    return candidate(r.choices[0].message)


def fan_out(llm: OpenAI, model: str, messages: list, tools: list,
            temperature: float, n: int, first: int,
            parallel: bool, prof: Profiler,
            turn: int) -> list[Candidate]:
    """n candidates, numbered from `first`, in order."""
    def one(i: int) -> Candidate:
        return sample(llm, model, messages, tools, temperature,
                      prof, turn, i)
    idx = range(first, first + n)
    if not parallel or n == 1:
        return [one(i) for i in idx]
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(one, idx))


def propose(llm: OpenAI, model: str, messages: list, tools: list,
            search: Search, prof: Profiler,
            turn: int) -> list[Candidate]:
    if search.gate is Gate.ALWAYS:
        return fan_out(llm, model, messages, tools,
                       search.temperature, search.width, 0,
                       search.parallel, prof, turn)
    greedy = fan_out(llm, model, messages, tools, 0.0, 1, 0,
                     False, prof, turn)
    if search.width == 1 or not decides(greedy[0]):
        return greedy
    return greedy + fan_out(llm, model, messages, tools,
                            search.temperature, search.width - 1,
                            1, search.parallel, prof, turn)


def choose(llm: OpenAI, model: str, messages: list, tools: list,
           cands: list[Candidate], search: Search,
           prof: Profiler, turn: int) -> Candidate:
    """A candidate that calls a tool beats one that does not;
    if they all agree there is nothing to judge."""
    acting = [c for c in cands if c.calls] or cands
    if len(acting) == 1 or distinct(acting) == 1:
        return acting[0]
    if search.select is Select.VOTE:
        return acting[vote(acting)]
    return acting[judge(llm, model, messages, tools, acting,
                        prof, turn)]


def run_episode(env, llm: OpenAI, model: str, variant: str | None,
                max_turns: int, prof: Profiler | None = None,
                seed: int | None = None,
                search: Search = DEFAULT) -> dict:
    prof = prof or Profiler()
    meta = begin(env, prof, variant, seed)
    prof.meta["search"] = asdict(search)
    tools = tool_specs(env)
    messages = [{"role": "system",
                 "content": meta["instruction"] + "\n\n" + GUIDE},
                {"role": "user", "content": "Your shift starts now."}]
    nudges, step = 0, None
    prof.meta["stopped"] = "turn limit"  # unless something else does
    for turn in range(max_turns):
        with prof.span("search.decide", turn=turn) as sp:
            try:
                cands = propose(llm, model, messages, tools,
                                search, prof, turn)
                best = choose(llm, model, messages, tools, cands,
                              search, prof, turn)
            except BadRequestError as e:
                # the conversation outgrew the model, as agent.py
                if "context length" not in str(e):
                    raise
                prof.meta["stopped"] = "context full"
                break
            sp.set(candidates=len(cands), distinct=distinct(cands),
                   pick=cands.index(best))
        msg = best.message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            nudges += 1
            if nudges > 2:
                prof.meta["stopped"] = "no tool calls"
                break
            messages.append({"role": "user", "content": NUDGE})
            continue
        step = run_calls(env, prof, msg.tool_calls, messages)
        if step is not None and step.done:
            prof.meta["stopped"] = None  # the episode ended itself
            break
    if step is None or not step.done:  # out of turns: score it
        step = call_tool(env, prof, "finish", {})
    return report(step, prof, model, search.label, messages)


def add_args(p: argparse._ActionsContainer) -> None:
    """The search flags, for this CLI and rollouts.py."""
    d = DEFAULT
    p.add_argument("--width", type=int, default=d.width,
                   help="search: candidates per searched turn")
    p.add_argument("--gate", type=Gate, default=d.gate,
                   choices=list(Gate))
    p.add_argument("--select", type=Select, default=d.select,
                   choices=list(Select))
    p.add_argument("--temperature", type=float,
                   default=d.temperature,
                   help="search: of the sampled candidates")
    p.add_argument("--sequential", action="store_true",
                   help="search: sample candidates one at a time")


def from_args(a: argparse.Namespace) -> Search:
    if a.width < 1:
        raise ValueError(f"--width must be >= 1, got {a.width}")
    return Search(width=a.width, gate=a.gate, select=a.select,
                  temperature=a.temperature,
                  parallel=not a.sequential)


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
                          search=from_args(a))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
