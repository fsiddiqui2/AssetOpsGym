"""Serve a non-thinking Qwen3 LoRA as it was trained (T12).

    python t12/keep_think.py --data sft.jsonl \\
      --out qwen3_keep_think.jinja

Qwen3's default chat template writes an empty <think></think>
block on the last assistant turn (thinking off) and drops it from
earlier ones, so from turn 2 on vLLM shows a history without
those blocks. Patching one condition keeps the empty block on
every assistant turn so training and serving prompts match
turn for turn.
"""

from __future__ import annotations

import argparse
import json
import re

OPEN = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"
CONDITION = "loop.last or (not loop.last and reasoning_content)"


def patch_template(tpl: str) -> str:
    """Patch Qwen3's chat template so every assistant turn keeps
    its think block in multi-turn history."""
    if tpl.count(CONDITION) != 1:
        raise ValueError("unexpected Qwen3 chat_template shape")
    return tpl.replace(CONDITION, "true")


def v1_text(tok, ex: dict) -> str:
    """The training text with an empty think block per turn."""
    text = tok.apply_chat_template(
        ex["messages"], tools=ex["tools"], tokenize=False,
        enable_thinking=False)
    text = re.sub(re.escape(OPEN) + r"<think>.*?</think>\s*",
                  OPEN, text, flags=re.S)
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
    patched = patch_template(tok.chat_template)
    rows = [json.loads(line)
            for line in open(a.data)][:a.episodes]
    checked = 0
    for ex in rows:
        text = v1_text(tok, ex)
        for n, m in enumerate(ex["messages"]):
            if m["role"] != "assistant":
                continue
            prompt = tok.apply_chat_template(
                ex["messages"][:n], tools=ex["tools"],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=False, chat_template=patched)
            if not text.startswith(prompt):
                at = next((c for c, (x, y) in enumerate(
                    zip(text, prompt)) if x != y),
                    min(len(text), len(prompt)))
                raise SystemExit(
                    f"message {n}: differs at char {at}\n"
                    f" train: {text[at - 80:at + 80]!r}\n"
                    f" serve: {prompt[at - 80:at + 80]!r}")
            checked += 1
    open(a.out, "w").write(patched)
    print(f"v1 training text matches patched template on "
          f"{checked} turns; wrote {a.out}")


if __name__ == "__main__":
    main()
