"""Corrections for fine-tuning: the expert takes over from a
student that went wrong, in the same episode (T12, DAgger).

    uv run python -m assetopsgym.correct_agent --student scripted \\
      --envs 8 --episodes 76 --variant <suite> --seed0 1000
    ... --student expert-lora   # a served model (OPENAI_BASE_URL)

v1 was trained on perfect histories only. One wrong first turn
and it stopped calling tools. Here some turns are the student's
(a served model, or the expert's turn with a scripted mistake)
and the rest are the expert's answer to the conversation as it
then stands. Only the expert's turns carry "train": true in the
saved transcript; t12/build_sft.py keeps the mark and the trainer
masks the rest.

Takeover is expert_agent.Script with its state (date, readings,
silenced rules, filed orders) read back from the conversation
before every turn. With no student it is the expert, word for
word (tests/test_correct_agent.py).
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import timedelta

from openai import OpenAI

from assetopsgym.agent import (begin, chat, drive, first_messages,
                               report, tool_specs)
from assetopsgym.checkin import HISTORY_DAYS, parse_time
from assetopsgym.drift_check_agent import RATE_CHECKS, WATCH
from assetopsgym.expert_agent import (DEFAULT, DEFAULT_LIMIT, RULES,
                                      SILENCE_H, Message, Script,
                                      save_tools, shown_z,
                                      visible_stats)
from assetopsgym.profiling import Profiler

NAME = "correct"
DAY = timedelta(hours=24)
WATCHED = [n for n, _, _ in WATCH]
MAX_STALLS = 2  # agent.drive() ends the episode at the third
P_FIRST, P_LATER = 0.6, 0.3  # share of turns the student takes


class Takeover(Script):
    """The expert, from any point of a conversation."""

    def results(self):
        """(call id, tool, arguments, result) of every tool call
        that did not fail, in order."""
        calls = {c["id"]: c["function"] for m in self.messages
                 for c in m.get("tool_calls") or []}
        for m in self.messages:
            if m["role"] != "tool":
                continue
            f = calls[m["tool_call_id"]]
            try:
                args = json.loads(f["arguments"])
                data = json.loads(m["content"].split("\n[")[0])
            except ValueError:  # bad arguments, a cut-off result
                continue
            if isinstance(data, dict) and "error" not in data:
                yield m["tool_call_id"], f["name"], args, data

    def sync(self) -> None:
        self.now, self.filed, shelved = self.start, set(), {}
        self.base_ids, windows = {}, {}
        first = self.start - timedelta(days=HISTORY_DAYS)
        for cid, name, args, data in self.results():
            if name == "advance_time":
                self.now = parse_time(data["sim_time"])
            elif name == "suppress_alert":
                shelved[data["rule"]] = parse_time(
                    data["shelved_until"])
            elif name == "create_work_order":
                self.filed.add(args.get("failure_code"))
            elif (name == "sensor_stats"
                  and args.get("sensor") in WATCHED
                  and args.get("start") and args.get("end")):
                a, b = (parse_time(args[k]) for k in ("start", "end"))
                if (a, b) == (first, self.start):
                    self.base_ids[cid] = args["sensor"]
                elif b - a == DAY and b <= self.now:
                    windows.setdefault(b, {})[cid] = args["sensor"]
        self.silenced_at = min(
            shelved.get(r, self.start) for r in RULES
        ) - timedelta(hours=SILENCE_H)
        self.now_ids = windows.pop(self.now, {})
        base = visible_stats(self.messages, self.base_ids)
        self.shown = {n: [] for n in WATCHED}
        for at in sorted(windows):
            seen = shown_z(base, visible_stats(self.messages,
                                               windows[at]))
            for n, z in seen.items():
                self.shown[n].append(z)
        self.hidden_z = {n: [] for n in WATCHED}
        for k in range(RATE_CHECKS, 0, -1):
            at = self.now - k * timedelta(hours=self.cfg.step_hours)
            if at > self.start:
                for n, z in self.hidden(at).items():
                    self.hidden_z[n].append(z)

    def __call__(self, turn: int) -> Message:
        self.sync()
        base = [n for n in WATCHED if n not in self.base_ids.values()]
        now = [n for n in WATCHED if n not in self.now_ids.values()]
        if self.now == self.start:
            return self.set_up(base)
        if (base or now) and self.now < self.end:
            return self.read_first(base, now)
        return self.check()

    def baseline_calls(self, names: list[str]) -> list:
        return [self.stats_call(
            n, self.start - timedelta(days=HISTORY_DAYS), self.start)
            for n in names]

    def set_up(self, base: list[str]) -> Message:
        silenced = self.silenced_at >= self.start
        if len(base) == len(WATCHED) and not silenced:
            return self.first()
        calls = [] if silenced else self.silence()
        adv, at = self.advance()
        return Message(
            "The clock is still at the start of the shift, so I "
            "finish the setup and advance "
            f"{adv[0].args['hours']:g} h.",
            calls + self.baseline_calls(base) + adv + self.reads(at))

    def read_first(self, base: list[str],
                   now: list[str]) -> Message:
        day = (self.now - self.start) / DAY
        total = (self.end - self.start) / DAY
        calls = self.baseline_calls(base) + [
            self.stats_call(n, self.now - DAY, self.now) for n in now]
        return Message(
            f"Day {day:.0f} of {total:.0f}. Some readings are "
            "missing, so I read them before I decide anything.",
            calls)


def spoil(script: Takeover, msg: Message, rng: random.Random,
          stalls: int) -> Message:
    """The expert's turn with one of the mistakes v1 made."""
    names = [c.name for c in msg.tool_calls]
    kinds = ["again", "no_read", "short"]
    if stalls < MAX_STALLS:
        kinds += ["stall"] * 2
    if "suppress_alert" in names:
        kinds += ["rules"] * 4
    kind = rng.choice(kinds)
    if kind == "stall":
        return Message(msg.content)
    if kind == "rules":  # skips one, invents one, repeats some
        keep = list(RULES)
        keep.remove(rng.choice(RULES))
        keep += ["power_while_on"] + rng.choices(
            keep, k=rng.randrange(0, 8))
        rest = [c for c in msg.tool_calls
                if c.name != "suppress_alert"]
        return Message(msg.content, [script.call(
            "suppress_alert", {"rule": r, "hours": SILENCE_H})
            for r in keep] + rest)
    if kind == "again":  # reads the same day again, time frozen
        return Message(msg.content, [
            script.stats_call(n, script.now - DAY, script.now)
            for n in WATCHED])
    if "advance_time" not in names:
        return msg
    cut = names.index("advance_time")
    if kind == "no_read":
        return Message(msg.content, msg.tool_calls[:cut + 1])
    # advances less than it says
    hours = min(rng.choice((24.0, 48.0)),
                msg.tool_calls[cut].args["hours"])
    return Message(msg.content, msg.tool_calls[:cut] + [
        script.call("advance_time", {"hours": hours})])


def run_episode(env, llm: OpenAI | None, model: str,
                variant: str | None, max_turns: int,
                prof: Profiler, seed: int) -> dict:
    """model "scripted" spoils the expert's own turns; "none"
    leaves every turn to the expert."""
    meta = begin(env, prof, variant, seed)
    tools = tool_specs(env)
    save_tools(tools)
    messages = first_messages(meta, max_turns)
    script = Takeover(env, prof, meta, messages, DEFAULT)
    rng = random.Random(f"{variant} {seed} {model}")
    trained: list[int] = []
    stalls = 0

    def decide(turn: int):
        nonlocal stalls
        p = 0 if model == "none" else P_LATER if turn else P_FIRST
        if rng.random() < p:
            if model == "scripted":
                now = script(turn)
                # script() moved its clock; spoil needs the real one
                script.sync()
                msg = spoil(script, now, rng, stalls)
            else:
                msg = chat(llm, model, messages, tools, prof,
                           "llm.chat", turn)
            if msg.tool_calls or stalls < MAX_STALLS:
                stalls += not msg.tool_calls
                return msg
        trained.append(len(messages))
        return script(turn)

    step = drive(env, prof, messages, max_turns, decide, meta)
    for i in trained:
        messages[i]["train"] = True
    return report(step, prof, model, NAME, messages)


def main():
    from assetopsgym import AssetOpsGymEnv
    from assetopsgym.rollouts import jobs, run_batch
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--student", required=True,
                   help="scripted, none, or a served model's name")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--variant", nargs="+", required=True)
    p.add_argument("--seed0", type=int, default=1000)
    a = p.parse_args()
    llm = None if a.student in ("scripted", "none") else OpenAI()

    def open_env():
        return AssetOpsGymEnv(base_url=a.url,
                              message_timeout_s=300).sync()

    def run_one(env, job):
        return run_episode(env, llm, a.student, job.variant,
                           DEFAULT_LIMIT, Profiler(), job.seed)

    done, errors, wall_s = run_batch(
        jobs(a.variant, a.episodes, a.seed0), a.envs, open_env,
        run_one)
    print(json.dumps({
        "episodes": len(done), "errors": errors,
        "wall_min": round(wall_s / 60, 1),
        "mean_score": sum(d["score"] for d in done)
        / max(1, len(done))}, indent=2))


if __name__ == "__main__":
    main()
