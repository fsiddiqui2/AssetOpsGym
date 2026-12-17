"""LoRA / QLoRA SFT and RFT continuation on Qwen3-8B (T12).

Standalone (stdlib + torch + transformers + peft), so it runs on
any 80 GB pod (or a 40 GB A100 with --qlora):

    python t12/train_lora.py --data sft.jsonl --out lora --check
    python t12/train_lora.py --data sft.jsonl --out lora
    python t12/train_lora.py --data rft.jsonl --out lora_rft \\
      --init-adapter lora --epochs 1 --lr 3e-5

Default (--thinking off) trains and exports qwen3_keep_think.jinja
inside --out so every assistant turn keeps its prefilled empty
<think></think> block across history, matching Qwen3's non-thinking
serving prior on turn 1 and multi-turn history on turns 2+. Serve:

    vllm serve Qwen/Qwen3-8B --enable-lora --max-lora-rank 16 \\
      --lora-modules expert=/path/to/lora \\
      --chat-template /path/to/lora/qwen3_keep_think.jinja \\
      --default-chat-template-kwargs '{"enable_thinking": false}'
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

OPEN = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"
END = "<|im_end|>"
CONDITION = "loop.last or (not loop.last and reasoning_content)"
TEMPLATE_FILE = "qwen3_keep_think.jinja"
STATE_FILE = "train_state.json"
OPT_FILE = "trainer_state.pt"


def resume_slice(order: list[int], start_step: int,
                 accum: int) -> list[int]:
    """Remaining micro-step indices when resuming after start_step."""
    return order[start_step * accum:]


def write_state(out: Path, step: int, steps: int,
                thinking: bool) -> None:
    (out / STATE_FILE).write_text(json.dumps({
        "step": step, "steps": steps, "thinking": thinking}))


def read_state(out: Path) -> dict | None:
    p = out / STATE_FILE
    return json.loads(p.read_text()) if p.exists() else None


def save_checkpoint(out: Path, step: int, steps: int,
                    thinking: bool, model, tok, opt, sched,
                    tpl: str | None) -> None:
    import torch
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    if tpl is not None:
        (out / TEMPLATE_FILE).write_text(tpl)
    write_state(out, step, steps, thinking)
    torch.save({"step": step, "opt": opt.state_dict(),
                "sched": sched.state_dict()}, out / OPT_FILE)


def patch_template(tpl: str) -> str:
    if tpl.count(CONDITION) != 1:
        raise ValueError("unexpected Qwen3 chat_template shape")
    return tpl.replace(CONDITION, "true")


def template_for(tok, thinking: bool) -> str | None:
    return None if thinking else patch_template(tok.chat_template)


def render(tok, ex: dict,
           thinking: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """Episode text and (start, end) character spans to train on.

    With thinking=False (default), uses the patched Qwen3 template
    so every assistant turn opens with OPEN + THINK; because vLLM's
    generation prompt prefills OPEN + THINK before sampling, each
    trained span starts right after OPEN + THINK and ends after END.
    """
    tpl = template_for(tok, thinking)
    text = tok.apply_chat_template(
        ex["messages"], tools=ex["tools"], tokenize=False,
        enable_thinking=thinking, chat_template=tpl)
    prefix = OPEN if thinking else OPEN + THINK
    if thinking and "<think>" in text:
        raise ValueError("think block in thinking=True render")
    spans, i = [], 0
    while True:
        j = text.find(OPEN, i)
        if j < 0:
            break
        if not text.startswith(prefix, j):
            raise ValueError(f"turn at {j} missing {prefix!r}")
        k = text.find(END, j)
        spans.append((j + len(prefix), k + len(END)))
        i = k + len(END)
    return text, spans


def prompt_at(tok, ex: dict, i: int,
              thinking: bool = False) -> str:
    """Exact prompt vLLM sends before assistant message i."""
    tpl = template_for(tok, thinking)
    return tok.apply_chat_template(
        ex["messages"][:i], tools=ex["tools"], tokenize=False,
        add_generation_prompt=True, enable_thinking=thinking,
        chat_template=tpl)


def check_prefixes(tok, ex: dict,
                   thinking: bool = False) -> int:
    """Verify both string and token-ID prefix parity on every
    assistant turn."""
    text, spans = render(tok, ex, thinking)
    full_ids = tok(text, add_special_tokens=False)["input_ids"]
    turns = [n for n, m in enumerate(ex["messages"])
             if m["role"] == "assistant"]
    if len(turns) != len(spans):
        raise AssertionError((len(turns), len(spans)))
    for n, (s0, _) in zip(turns, spans):
        p = prompt_at(tok, ex, n, thinking)
        if text[:s0] != p:
            at = next((c for c, (x, y) in enumerate(zip(text, p))
                       if x != y), min(len(text), len(p)))
            raise AssertionError(
                f"turn {n}: char mismatch at {at}:\n"
                f" train: {text[at - 80:at + 80]!r}\n"
                f" infer: {p[at - 80:at + 80]!r}")
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        if full_ids[:len(p_ids)] != p_ids:
            raise AssertionError(
                f"turn {n}: BPE token boundary mismatch at end "
                f"of prompt ({len(p_ids)} prompt tokens)")
    return len(turns)


def encode(tok, ex: dict, thinking: bool = False) -> dict:
    text, spans = render(tok, ex, thinking)
    enc = tok(text, return_offsets_mapping=True,
              add_special_tokens=False)
    labels = [-100] * len(enc["input_ids"])
    s = 0
    for n, (a, _) in enumerate(enc["offset_mapping"]):
        while s < len(spans) and a >= spans[s][1]:
            s += 1
        if s < len(spans) and spans[s][0] <= a < spans[s][1]:
            labels[n] = enc["input_ids"][n]
    return {"input_ids": enc["input_ids"], "labels": labels,
            "text": text, "spans": spans}


def probe(model, tok, rows: list[dict], thinking: bool) -> None:
    """Greedy next turn at 3 points of two episodes."""
    import torch
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    for ex in rows[:2]:
        turns = [n for n, m in enumerate(ex["messages"])
                 if m["role"] == "assistant"]
        picks = sorted({turns[0], turns[min(1, len(turns) - 1)],
                        turns[min(4, len(turns) - 1)]})
        for n in picks:
            p = prompt_at(tok, ex, n, thinking)
            ids = tok(p, return_tensors="pt",
                      add_special_tokens=False).input_ids.to("cuda")
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=400,
                                     do_sample=False, use_cache=True)
            said = tok.decode(out[0, ids.shape[1]:],
                              skip_special_tokens=False)
            print(json.dumps({
                "episode": ex["meta"], "message": n,
                "thinking": thinking,
                "tool_calls": said.count("<tool_call>"),
                "says": said[:300]}), flush=True)


def chunked_loss(lm_head, h, y, chunk: int = 2048):
    """Mean cross-entropy over (h, y), recomputing logits per chunk."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def piece(hh, yy):
        return F.cross_entropy(lm_head(hh).float(), yy,
                               reduction="sum")
    total = h.new_zeros((), dtype=torch.float32)
    for a in range(0, h.shape[0], chunk):
        total = total + checkpoint(
            piece, h[a:a + chunk], y[a:a + chunk],
            use_reentrant=False)
    return total / max(1, h.shape[0])


def load_base(model_name: str, qlora: bool):
    import torch
    from transformers import AutoModelForCausalLM
    qcfg = None
    if qlora:
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, quantization_config=qcfg,
        attn_implementation="sdpa", device_map={"": 0})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--thinking", choices=("off", "on"),
                   default="off",
                   help="off = keep_think template (recommended)")
    p.add_argument("--init-adapter", default=None,
                   help="continue training from a saved LoRA dir")
    p.add_argument("--resume", action="store_true",
                   help="resume from --out checkpoint if present")
    p.add_argument("--save-every", type=int, default=10,
                   help="save checkpoint to --out every N steps")
    p.add_argument("--qlora", action="store_true",
                   help="4-bit NF4 base weights (~30 GB on 40 GB GPU)")
    p.add_argument("--max-len", type=int, default=40960)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--check", action="store_true",
                   help="render, prove prompts match, and exit")
    p.add_argument("--probe", metavar="ADAPTER",
                   help="load this LoRA, probe 3 turns, and exit")
    a = p.parse_args()
    thinking = a.thinking == "on"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(line) for line in open(a.data)]
    if a.probe:
        from peft import PeftModel
        base = load_base(a.model, a.qlora)
        probe(PeftModel.from_pretrained(base, a.probe), tok, rows,
              thinking)
        return

    checked = sum(check_prefixes(tok, r, thinking)
                  for r in rows[:5 if a.check else 1])
    print(f"prompts match training text & tokens on {checked} turns "
          f"(thinking={a.thinking})")
    data, skipped = [], 0
    for r in rows:
        e = encode(tok, r, thinking)
        if len(e["input_ids"]) > a.max_len:
            skipped += 1
            continue
        data.append(e)
    lens = sorted(len(e["input_ids"]) for e in data)
    trained = sum(sum(x != -100 for x in e["labels"]) for e in data)
    print(json.dumps({
        "episodes": len(data), "skipped_too_long": skipped,
        "thinking": a.thinking, "qlora": a.qlora,
        "init_adapter": a.init_adapter,
        "tokens_median": lens[len(lens) // 2] if lens else 0,
        "tokens_max": lens[-1] if lens else 0,
        "trained_tokens": trained,
        "trained_share": round(trained / max(1, sum(lens)), 3)}))
    if a.check:
        e = data[0]
        print(f"--- {len(e['spans'])} trained spans; first three:")
        for s0, s1 in e["spans"][:3]:
            print(repr(e["text"][max(0, s0 - 60):s0]), "|>>",
                  repr(e["text"][s0:min(s1, s0 + 260)]))
        return

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    out_dir = Path(a.out)
    prev = read_state(out_dir) if a.resume else None
    adapter = str(out_dir) if prev else a.init_adapter
    base = load_base(a.model, a.qlora)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if adapter:
        model = PeftModel.from_pretrained(
            base, adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    inner = model.base_model.model
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = max(1, int(len(data) * a.epochs) // a.accum)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(
            math.pi * max(0, s - warm)
            / max(1, steps - warm)))))
    start_step = 0
    if prev:
        start_step = int(prev["step"])
        opt_pt = out_dir / OPT_FILE
        if opt_pt.exists():
            ckpt = torch.load(opt_pt, map_location="cpu",
                              weights_only=True)
            opt.load_state_dict(ckpt["opt"])
            sched.load_state_dict(ckpt["sched"])
        print(f"resuming from step {start_step}/{steps}",
              flush=True)
    g = torch.Generator().manual_seed(0)
    order: list[int] = []
    while len(order) < steps * a.accum:
        order += torch.randperm(len(data), generator=g).tolist()
    order = order[:steps * a.accum]
    remaining = resume_slice(order, start_step, a.accum)
    tpl = template_for(tok, thinking)
    model.train()
    t0, run = time.time(), 0.0
    for n, idx in enumerate(remaining):
        e = data[idx]
        ids = torch.tensor([e["input_ids"]], device="cuda")
        y = torch.tensor(e["labels"][1:], device="cuda")
        h = inner.model(input_ids=ids).last_hidden_state[0, :-1]
        m = y != -100
        loss = chunked_loss(inner.lm_head, h[m], y[m]) / a.accum
        loss.backward()
        run += loss.item()
        if (n + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step = start_step + (n + 1) // a.accum
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(json.dumps({
                "step": step, "of": steps, "loss": round(run, 4),
                "lr": sched.get_last_lr()[0],
                "min": round((time.time() - t0) / 60, 1),
                "mem_gb": round(mem, 1)}), flush=True)
            if a.save_every > 0 and step % a.save_every == 0:
                save_checkpoint(out_dir, step, steps, thinking,
                                model, tok, opt, sched, tpl)
                print(f"checkpoint saved at step {step}",
                      flush=True)
            run = 0.0
    save_checkpoint(out_dir, steps, steps, thinking, model, tok,
                    opt, sched, tpl)
    print("saved", a.out)
    probe(model, tok, rows, thinking=thinking)


if __name__ == "__main__":
    main()
