"""T12 v1 LoRA training with a profile, run inside the Modal
container (t12/modal_train.py). Same recipe as train_lora.py
(its chunked_loss and encode, same model setup, schedule and
seed); only the rendering differs: v1, keep_think.v1_text
(thinking off, every assistant turn opened with an empty think
block), trained on what the model writes after that block.

Writes to OUT: steps.jsonl (one line per micro-batch: CUDA-event
phase times, tokens, memory), gpu.csv (nvidia-smi at 1 Hz),
profile/ (torch.profiler window: Chrome trace + key_averages),
adapter/ (+ adapter_step<k>/ checkpoints), metrics.json.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.checkpoint import set_checkpoint_early_stop

import keep_think
import train_lora
from train_lora import END, OPEN, chunked_loss

HEAD = OPEN + keep_think.THINK
CONTEXT = 40960  # tokens served: nothing past it is ever seen
STALL_S = 1800  # watchdog: no optimizer step for 30 min


def render_all(tok, ex: dict) -> tuple[str, list[tuple[int, int]]]:
    """v1's text and every assistant turn's span: what the model
    writes after the empty think block, through <|im_end|>."""
    text = keep_think.v1_text(tok, ex)
    spans, i = [], 0
    while (j := text.find(HEAD, i)) >= 0:
        k = text.find(END, j)
        spans.append((j + len(HEAD), k + len(END)))
        i = k + len(END)
    return text, spans


def said(ex: dict) -> list[dict]:
    return [m for m in ex["messages"] if m["role"] == "assistant"]


def render_v1(tok, ex: dict) -> tuple[str, list[tuple[int, int]]]:
    """The spans to train on: every turn, or in a corrected
    episode (correct_agent.py) only those marked "train"."""
    text, spans = render_all(tok, ex)
    marked = any(m.get("train") for m in said(ex))
    return text, [s for s, m in zip(spans, said(ex), strict=True)
                  if m.get("train") or not marked]


def render_boosted(tok, ex: dict) -> tuple[str, list[tuple[int, int]]]:
    """The trained spans that count BOOST times: the first turn
    and the turns that file a work order."""
    text, trained = render_v1(tok, ex)
    _, spans = render_all(tok, ex)
    return text, [s for i, (s, m) in enumerate(zip(spans, said(ex)))
                  if s in trained and (i == 0 or any(
                      c["function"]["name"] == "create_work_order"
                      for c in m.get("tool_calls", [])))]


def encode(tok, ex: dict, boost: float) -> dict:
    """train_lora.encode, which looks render up by name, with a
    loss weight per token."""
    train_lora.render = render_boosted
    up = train_lora.encode(tok, ex)["labels"]
    train_lora.render = render_v1
    e = train_lora.encode(tok, ex)
    weights = [boost if u != -100 else 1.0 for u in up]
    return {"input_ids": e["input_ids"][:CONTEXT],
            "labels": e["labels"][:CONTEXT],
            "weights": weights[:CONTEXT]}


def check_v1(tok, rows: list[dict]) -> int:
    """Each served prompt (keep_think's template, thinking off)
    is exactly the v1 text up to that turn's span."""
    patched = keep_think.patch(tok.chat_template)
    n = 0
    for ex in rows:
        text, spans = render_all(tok, ex)
        turns = [i for i, m in enumerate(ex["messages"])
                 if m["role"] == "assistant"]
        assert len(turns) == len(spans), (len(turns), len(spans))
        for i, (s0, _) in zip(turns, spans):
            p = tok.apply_chat_template(
                ex["messages"][:i], tools=ex["tools"], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
                chat_template=patched)
            assert text[:s0] == p, f"turn at message {i} differs"
            n += 1
    return n


class Phases:
    """CUDA-event timing of decoder-layer forwards that run
    inside backward (checkpoint recompute), via module hooks."""

    def __init__(self, layers, lm_head):
        self.in_bwd = False
        self.pairs: dict[str, list] = {"recompute": [],
                                       "lm_head_recompute": []}
        self.open: dict[str, tuple] = {}
        # transformers 5 checkpoints layer.forward, so the layer's
        # own hooks run outside it: hook its first and last parts
        for i, m in enumerate(layers):
            self._hook(m.input_layernorm, m.mlp, f"L{i}", "recompute")
        self._hook(lm_head, lm_head, "head", "lm_head_recompute")

    def _hook(self, first, last, tag: str, key: str) -> None:
        def pre(mod, args):
            if self.in_bwd:
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                rf = record_function(key)
                rf.__enter__()
                self.open[tag] = (e, rf)

        def post(mod, args, out):
            if tag in self.open:
                e, rf = self.open.pop(tag)
                rf.__exit__(None, None, None)
                f = torch.cuda.Event(enable_timing=True)
                f.record()
                self.pairs[key].append((e, f))
        first.register_forward_pre_hook(pre)
        last.register_forward_hook(post)

    def drain(self) -> dict[str, float]:
        out = {k: sum(a.elapsed_time(b) for a, b in v)
               for k, v in self.pairs.items()}
        for v in self.pairs.values():
            v.clear()
        return out


def gpu_sampler(path: Path) -> subprocess.Popen:
    q = ("timestamp,utilization.gpu,utilization.memory,memory.used,"
         "power.draw,clocks.sm,temperature.gpu")
    f = path.open("w")
    f.write(q + "\n")
    f.flush()
    return subprocess.Popen(
        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,"
         "nounits", "-lms", "1000"], stdout=f)


def watchdog(last: list[float], commit: Callable[[], None]) -> None:
    def run():
        while True:
            time.sleep(60)
            if time.time() - last[0] > STALL_S:
                print("WATCHDOG: no progress for 30 min", flush=True)
                commit()
                os._exit(3)
    threading.Thread(target=run, daemon=True).start()


def gb(x: int) -> float:
    return round(x / 2**30, 2)


def export_profile(prof, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "trace.json"
    prof.export_chrome_trace(str(raw))
    with raw.open("rb") as a, gzip.open(str(raw) + ".gz", "wb") as b:
        shutil.copyfileobj(a, b)
    raw.unlink()
    ka = prof.key_averages()
    for key in ("self_cuda_time_total", "cuda_time_total"):
        (out / f"{key}.txt").write_text(
            ka.table(sort_by=key, row_limit=40, max_name_column_width=90))
    (out / "self_cpu_time_total.txt").write_text(
        ka.table(sort_by="self_cpu_time_total", row_limit=30))


def train(data_path: str, model_name: str, out: Path,
          commit: Callable[[], None], steps_cap: int, accum: int,
          epochs: float, lr: float, rank: int, probe: bool,
          resume: Path | None = None, done: int = 0,
          boost: float = 1.0, save_every: int = 10) -> dict:
    """resume: an adapter to start from. With `done`, it was saved
    after that step of this run: continues its data order, LR
    schedule and, if it has an opt.pt, AdamW's state."""
    from peft import (LoraConfig, get_peft_model, load_peft_weights,
                      set_peft_model_state_dict)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    smi = gpu_sampler(out / "gpu.csv")
    last = [time.time()]
    watchdog(last, commit)
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    rows = [json.loads(x) for x in open(data_path)]
    checked = check_v1(tok, rows)
    print(f"v1 text matches the keep_think prompts on {checked} turns",
          flush=True)
    data = [encode(tok, r, boost) for r in rows]
    lens = sorted(len(e["input_ids"]) for e in data)
    trained = sum(sum(x != -100 for x in e["labels"]) for e in data)
    stats = {"episodes": len(data), "tokens_median": lens[len(lens) // 2],
             "tokens_max": lens[-1], "tokens_total": sum(lens),
             "trained_tokens": trained}
    print(json.dumps(stats), flush=True)
    t_render = time.time() - t_start

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    if resume:
        r = set_peft_model_state_dict(
            model, load_peft_weights(str(resume), device="cuda"))
        assert not r.unexpected_keys, r.unexpected_keys
        b = [q for n, q in model.named_parameters() if "lora_B" in n]
        assert all(q.any() for q in b), "adapter not loaded"
        print(f"resumed {resume} after step {done}", flush=True)
    inner = model.base_model.model
    params = [q for q in model.parameters() if q.requires_grad]
    n_lora = sum(q.numel() for q in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = max(1, int(len(data) * epochs) // accum)
    if steps_cap:
        steps = min(steps, steps_cap)
    warm = max(1, steps // 20)

    def scale(s: int) -> float:
        return min((s + 1) / warm, 0.5 * (1 + torch.cos(torch.tensor(
            3.14159 * max(0, s - warm) / max(1, steps - warm))).item()))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: scale(s + done))
    if done and (resume / "opt.pt").exists():
        state = torch.load(resume / "opt.pt", map_location="cuda")
        opt.load_state_dict(state["opt"])
        torch.cuda.set_rng_state(state["rng"].cpu())
        print("optimizer state restored", flush=True)
    g = torch.Generator().manual_seed(0)
    order: list[int] = []
    while len(order) < steps * accum:
        order += torch.randperm(len(data), generator=g).tolist()
    order = order[:steps * accum]
    t_load = time.time() - t_start - t_render
    after_load = torch.cuda.memory_allocated()
    print(f"model ready: {gb(after_load)} GB, {n_lora} LoRA params, "
          f"{steps} steps", flush=True)

    phases = Phases(inner.model.layers, inner.lm_head)
    # window: 1 warm-up micro-batch, then the 2 micro-batches that
    # close optimizer step 2 (the last one includes opt.step)
    p_warm = 2 * accum - 3 if steps >= 2 else -1
    prof = profile(activities=[ProfilerActivity.CPU,
                               ProfilerActivity.CUDA],
                   record_shapes=True, profile_memory=True,
                   with_stack=False)
    log = (out / "steps.jsonl").open("w")
    model.train()
    t0, run, peak = time.time(), 0.0, 0
    last[0] = time.time()
    for n, idx in enumerate(order[done * accum:], done * accum):
        e = data[idx]
        profiled = 0 <= p_warm < n <= p_warm + 2
        if n == p_warm >= 0:
            prof.start()
        torch.cuda.reset_peak_memory_stats()
        w0 = time.perf_counter()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        ev[0].record()
        ids = torch.tensor([e["input_ids"]], device="cuda")
        y = torch.tensor(e["labels"][1:], device="cuda")
        wt = torch.tensor(e["weights"][1:], device="cuda")
        with set_checkpoint_early_stop(False), record_function("forward"):
            h = inner.model(input_ids=ids).last_hidden_state[0, :-1]
        ev[1].record()
        with set_checkpoint_early_stop(False), record_function("loss"):
            m = y != -100
            loss = chunked_loss(inner.lm_head, h[m], y[m],
                                wt[m]) / accum
        ev[2].record()
        phases.in_bwd = True
        with record_function("backward"):
            loss.backward()
        phases.in_bwd = False
        ev[3].record()
        run += loss.item()
        rec = {"n": n, "step": n // accum + 1, "episode": idx,
               "tokens": len(e["input_ids"]), "trained": int(m.sum()),
               "profiled": profiled}
        if (n + 1) % accum == 0:
            ev[4].record()
            with record_function("optimizer"):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            ev[5].record()
        torch.cuda.synchronize()
        wall = time.perf_counter() - w0
        if 0 <= p_warm <= n <= p_warm + 2:
            prof.step()
        if n == p_warm + 2 and p_warm >= 0:
            prof.stop()
            export_profile(prof, out / "profile")
            del prof
        ph = phases.drain()
        rec.update({
            "wall_s": round(wall, 4),
            "fwd_ms": round(ev[0].elapsed_time(ev[1]), 2),
            "loss_ms": round(ev[1].elapsed_time(ev[2]), 2),
            "bwd_ms": round(ev[2].elapsed_time(ev[3]), 2),
            "recompute_ms": round(ph["recompute"], 2),
            "lm_head_recompute_ms": round(ph["lm_head_recompute"], 2),
            "opt_ms": round(ev[4].elapsed_time(ev[5]), 2)
            if (n + 1) % accum == 0 else 0.0,
            "loss": round(loss.item() * accum, 5),
            "alloc_gb": gb(torch.cuda.memory_allocated()),
            "peak_gb": gb(torch.cuda.max_memory_allocated()),
            "reserved_gb": gb(torch.cuda.memory_reserved())})
        peak = max(peak, torch.cuda.max_memory_allocated())
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (n + 1) % accum == 0:
            step = (n + 1) // accum
            last[0] = time.time()
            print(json.dumps({
                "step": step, "of": steps, "loss": round(run, 4),
                "lr": sched.get_last_lr()[0],
                "min": round((time.time() - t0) / 60, 1),
                "peak_gb": gb(peak)}), flush=True)
            run = 0.0
            if step % save_every == 0 and step < steps:
                ck = out / f"adapter_step{step}"
                model.save_pretrained(str(ck))
                torch.save({"opt": opt.state_dict(),
                            "rng": torch.cuda.get_rng_state()},
                           ck / "opt.pt")
                commit()
    train_s = time.time() - t0
    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    log.close()
    smi.terminate()
    res = {**stats, "steps": steps, "accum": accum,
           "micro_batches": len(order), "resumed_after_step": done,
           "lora_params": n_lora,
           "render_s": round(t_render, 1), "load_s": round(t_load, 1),
           "train_s": round(train_s, 1),
           "weights_gb": gb(after_load), "peak_alloc_gb": gb(peak),
           "max_reserved_gb": gb(torch.cuda.max_memory_reserved()),
           "torch": str(torch.__version__),
           "gpu": torch.cuda.get_device_name(0),
           "profile_window": [p_warm + 1, p_warm + 2]}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    commit()
    print(json.dumps(res), flush=True)
    if probe:
        tok.chat_template = keep_think.patch(tok.chat_template)
        try:
            train_lora.probe(model, tok, rows, thinking=False)
        except Exception as x:  # the adapter is saved either way
            print("probe failed:", repr(x), flush=True)
    return res
