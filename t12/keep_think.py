"""Serve the v1 LoRA the way it was trained (T12).

    python keep_think.py --data sft.jsonl --out qwen3_keep_think.jinja

v1 (train_lora.py before the render fix) trained every assistant
turn opened with an empty <think></think> block, as thinking-off
generation opens the turn being written. Qwen3's chat template
writes that block only on the last assistant turn and drops it
from earlier ones, so from the second turn on vLLM showed v1 a
history it never saw, and it stopped calling tools.

This writes a copy of Qwen3's template that keeps the empty block
on every assistant turn, also on those before a later user message
(the tool loop's nudge after a turn without a tool call), and
proves, turn by turn on a few episodes, that every prompt vLLM will build with it (thinking off)
is exactly the v1 training text up to that turn. Then:

    vllm serve Qwen/Qwen3-8B ... --lora-modules expert=/workspace/lora \\
      --chat-template qwen3_keep_think.jinja \\
      --default-chat-template-kwargs '{"enable_thinking": false}'
"""

from __future__ import annotations

import argparse
import json
import re

OPEN = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"
CONDITIONS = ("loop.last or (not loop.last and reasoning_content)",
              "loop.index0 > ns.last_query_index")


def patch(template: str) -> str:
    for c in CONDITIONS:
        if template.count(c) != 1:
            raise SystemExit("this Qwen3 template has a different "
                             "shape; not patching it")
        template = template.replace(c, "true")
    return template


def v1_text(tok, ex: dict) -> str:
    """The training text v1 was trained on (train_lora.py v1)."""
    text = tok.apply_chat_template(ex["messages"], tools=ex["tools"],
                                   tokenize=False, enable_thinking=False)
    text = re.sub(re.escape(OPEN) + r"<think>.*?</think>\s*", OPEN,
                  text, flags=re.S)
    return text.replace(OPEN, OPEN + THINK)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--episodes", type=int, default=5)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    patched = patch(tok.chat_template)
    rows = [json.loads(line) for line in open(a.data)][:a.episodes]
    checked = 0
    for ex in rows:
        text = v1_text(tok, ex)
        for n, m in enumerate(ex["messages"]):
            if m["role"] != "assistant":
                continue
            prompt = tok.apply_chat_template(
                ex["messages"][:n], tools=ex["tools"], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
                chat_template=patched)
            if not text.startswith(prompt):
                at = next((c for c, (x, y) in enumerate(zip(text, prompt))
                           if x != y), min(len(text), len(prompt)))
                raise SystemExit(
                    f"message {n}: differs at char {at}\n train: "
                    f"{text[at - 80:at + 80]!r}\n serve: "
                    f"{prompt[at - 80:at + 80]!r}")
            checked += 1
    open(a.out, "w").write(patched)
    print(f"v1 training text matches the patched template on {checked} "
          f"turns; wrote {a.out}")


if __name__ == "__main__":
    main()
