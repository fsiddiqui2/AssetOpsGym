"""LoRA on Qwen3-8B from the expert's transcripts (T12). On a GPU
host with 80 GB (A100/H100):

    python t12/train_lora.py --data sft.jsonl --out lora --check
    python t12/train_lora.py --data sft.jsonl --out lora
    python t12/train_lora.py --data sft.jsonl --out x --probe lora

Serve the result with thinking ON (no --default-chat-template-kwargs
'{"enable_thinking": false}'): that is how it was trained.

Each line of sft.jsonl (t12/build_sft.py) is one 60-day episode of
the tool loop's conversation. It is rendered with Qwen3's own chat
template and the gym's tool schemas, as vLLM renders the tool
loop's requests, with thinking on and no think blocks (see render()). Only the assistant turns are trained on:
what the expert said, the tools it called and their arguments,
each up to and including <|im_end|>. The tool results, the system
prompt and the budget lines are context.

A 60-day episode is ~25-35k tokens, so: batch 1, gradient
checkpointing, and the loss computed over the trained positions
only, in chunks, so the 152k-word logits never exist for the whole
sequence at once. --check renders the first example, prints its
length and the start of each trained span, and exits.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

OPEN = "<|im_start|>assistant\n"
END = "<|im_end|>"


def render(tok, ex: dict) -> tuple[str, list[tuple[int, int]]]:
    """The episode's text and the (start, end) character spans to
    train on: each assistant turn's body through <|im_end|>.

    Rendered with thinking ON and no think blocks anywhere, which is
    exactly what vLLM builds for the tool loop when it serves the
    model with thinking on: past assistant turns are plain content
    plus <tool_call>s, and the next turn is opened with a bare
    "<|im_start|>assistant\n". (v1 opened every turn with an empty
    <think></think>, as thinking-off generation does, but vLLM drops
    those from past turns, so from the second turn on the student
    saw a history it was never trained on and stopped calling
    tools.) check_prefixes() proves the match turn by turn."""
    text = tok.apply_chat_template(ex["messages"], tools=ex["tools"],
                                   tokenize=False, enable_thinking=True)
    if "<think>" in text:
        raise ValueError("a think block in the rendered episode")
    spans, i = [], 0
    while True:
        j = text.find(OPEN, i)
        if j < 0:
            break
        k = text.find(END, j)
        spans.append((j + len(OPEN), k + len(END)))
        i = k + len(END)
    return text, spans


def prompt_at(tok, ex: dict, i: int, thinking: bool = True) -> str:
    """What vLLM sends the model before message i (an assistant
    turn): the conversation so far plus the generation prompt."""
    return tok.apply_chat_template(ex["messages"][:i], tools=ex["tools"],
                                   tokenize=False,
                                   add_generation_prompt=True,
                                   enable_thinking=thinking)


def check_prefixes(tok, ex: dict) -> int:
    """Every assistant turn's inference prompt must be exactly the
    training text up to that turn's span. Returns turns checked."""
    text, spans = render(tok, ex)
    turns = [n for n, m in enumerate(ex["messages"])
             if m["role"] == "assistant"]
    assert len(turns) == len(spans), (len(turns), len(spans))
    for n, (s0, _) in zip(turns, spans):
        p = prompt_at(tok, ex, n)
        if text[:s0] != p:
            at = next((c for c, (x, y) in enumerate(zip(text, p))
                       if x != y), min(len(text), len(p)))
            raise AssertionError(
                f"turn at message {n}: prompt and training text differ "
                f"at char {at}:\n train: {text[at - 80:at + 80]!r}\n"
                f" infer: {p[at - 80:at + 80]!r}")
    return len(turns)


def encode(tok, ex: dict) -> dict:
    text, spans = render(tok, ex)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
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
    """Greedy next turn at a few points of two episodes, as vLLM
    would prompt it: does the model still call tools?"""
    model.eval()
    # training turned the KV cache off and checkpointing on; without
    # the cache each new token would re-read the whole 38k context
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    for ex in rows[:2]:
        turns = [n for n, m in enumerate(ex["messages"])
                 if m["role"] == "assistant"]
        for n in (turns[0], turns[1], turns[min(4, len(turns) - 1)]):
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


def chunked_loss(lm_head, h: torch.Tensor, y: torch.Tensor,
                 w: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Mean cross-entropy over (h, y) pairs weighted by w, a chunk
    of positions at a time, recomputing each chunk's logits in
    backward."""
    def piece(hh, yy, ww):
        return (F.cross_entropy(lm_head(hh).float(), yy,
                                reduction="none") * ww).sum()
    total = h.new_zeros((), dtype=torch.float32)
    for a in range(0, h.shape[0], chunk):
        total = total + checkpoint(piece, h[a:a + chunk], y[a:a + chunk],
                                   w[a:a + chunk], use_reentrant=False)
    return total / w.sum().clamp(min=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--max-len", type=int, default=40960)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--check", action="store_true",
                   help="render, prove the prompts match, and exit")
    p.add_argument("--probe", metavar="ADAPTER",
                   help="load this LoRA, generate a few next turns, exit")
    p.add_argument("--probe-thinking", choices=("on", "off"),
                   default="on", help="--probe's generation prompt")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(line) for line in open(a.data)]
    if a.probe:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, device_map={"": 0})
        probe(PeftModel.from_pretrained(base, a.probe), tok, rows,
              a.probe_thinking == "on")
        return
    checked = sum(check_prefixes(tok, r)
                  for r in rows[:5 if a.check else 1])
    print(f"prompts match the training text on {checked} turns")
    data, skipped = [], 0
    for r in rows:
        e = encode(tok, r)
        if len(e["input_ids"]) > a.max_len:
            skipped += 1
            continue
        data.append(e)
    lens = sorted(len(e["input_ids"]) for e in data)
    trained = sum(sum(x != -100 for x in e["labels"]) for e in data)
    print(json.dumps({
        "episodes": len(data), "skipped_too_long": skipped,
        "tokens_median": lens[len(lens) // 2] if lens else 0,
        "tokens_max": lens[-1] if lens else 0,
        "trained_tokens": trained,
        "trained_share": round(trained / max(1, sum(lens)), 3)}))
    if a.check:
        e = data[0]
        assert "<think>" not in e["text"]
        print(f"--- {len(e['spans'])} trained spans; the first three:")
        for s0, s1 in e["spans"][:3]:
            print(repr(e["text"][max(0, s0 - 60):s0]), "|>>",
                  repr(e["text"][s0:min(s1, s0 + 300)]))
        print("--- the text right before the first span:")
        print(e["text"][e["spans"][0][0] - 400:e["spans"][0][0]])
        return

    from peft import LoraConfig, get_peft_model
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    inner = model.base_model.model  # Qwen3ForCausalLM
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = max(1, int(len(data) * a.epochs) // a.accum)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + torch.cos(torch.tensor(
            3.14159 * max(0, s - warm) / max(1, steps - warm))).item())))
    g = torch.Generator().manual_seed(0)
    order = []
    while len(order) < steps * a.accum:
        order += torch.randperm(len(data), generator=g).tolist()
    order = order[:steps * a.accum]
    model.train()
    t0, run = time.time(), 0.0
    for n, idx in enumerate(order):
        e = data[idx]
        ids = torch.tensor([e["input_ids"]], device="cuda")
        y = torch.tensor(e["labels"][1:], device="cuda")
        h = inner.model(input_ids=ids).last_hidden_state[0, :-1]
        m = y != -100
        loss = chunked_loss(inner.lm_head, h[m], y[m],
                            torch.ones_like(y[m])) / a.accum
        loss.backward()
        run += loss.item()
        if (n + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step = (n + 1) // a.accum
            print(json.dumps({
                "step": step, "of": steps, "loss": round(run, 4),
                "lr": sched.get_last_lr()[0],
                "min": round((time.time() - t0) / 60, 1),
                "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30,
                                1)}), flush=True)
            run = 0.0
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved", a.out)
    probe(model, tok, rows, thinking=True)


if __name__ == "__main__":
    main()
