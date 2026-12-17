"""Unoptimized single-request Hugging Face transformers server (T15).

Speaks the OpenAI chat-completions and Prometheus /metrics routes on
:8001 so rollouts.py and infra/sweep.sh benchmark one-at-a-time
AutoModelForCausalLM.generate() (no PagedAttention, no cross-request
prefix cache, no continuous batching) with zero agent changes:

    python infra/hf_serve.py --model Qwen/Qwen3-8B --port 8001 \\
      --max-model-len 40960
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
SPECIAL_ENDS = ("<|im_end|>", "<|endoftext|>")


@dataclass(frozen=True, slots=True)
class ParsedReply:
    content: str | None
    tool_calls: list[dict]

    @property
    def finish_reason(self) -> str:
        return "tool_calls" if self.tool_calls else "stop"


@dataclass
class ServerCounters:
    requests: int = 0
    queue_s: float = 0.0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, queue_s: float, prefill_s: float,
               decode_s: float, e2e_s: float,
               prompt_tok: int, gen_tok: int) -> None:
        with self.lock:
            self.requests += 1
            self.queue_s += queue_s
            self.prefill_s += prefill_s
            self.decode_s += decode_s
            self.ttft_s += queue_s + prefill_s
            self.e2e_s += e2e_s
            self.prompt_tokens += prompt_tok
            self.generation_tokens += gen_tok

    def prometheus(self) -> str:
        with self.lock:
            lines = [
                f"vllm:e2e_request_latency_seconds_count "
                f"{self.requests}",
                f"vllm:e2e_request_latency_seconds_sum "
                f"{self.e2e_s:.6f}",
                f"vllm:time_to_first_token_seconds_sum "
                f"{self.ttft_s:.6f}",
                f"vllm:request_queue_time_seconds_sum "
                f"{self.queue_s:.6f}",
                f"vllm:request_prefill_time_seconds_sum "
                f"{self.prefill_s:.6f}",
                f"vllm:request_decode_time_seconds_sum "
                f"{self.decode_s:.6f}",
                f"vllm:prompt_tokens_total {self.prompt_tokens}",
                "vllm:prompt_tokens_cached_total 0",
                f"vllm:generation_tokens_total "
                f"{self.generation_tokens}",
            ]
        return "\n".join(lines) + "\n"


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI JSON-string tool arguments to dicts so HF
    Jinja chat templates do not double-encode them."""
    out: list[dict] = []
    for m in messages:
        copy = {"role": m["role"],
                "content": m.get("content") or ""}
        if m.get("tool_call_id"):
            copy["tool_call_id"] = m["tool_call_id"]
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            args = parsed
                    except ValueError:
                        pass
                fn["arguments"] = args
                calls.append({"id": tc.get("id", "call_0"),
                              "type": "function", "function": fn})
            copy["tool_calls"] = calls
        out.append(copy)
    return out


def parse_hermes_reply(raw: str) -> ParsedReply:
    """Extract Hermes <tool_call> blocks into OpenAI tool_calls."""
    text = raw
    for tok in SPECIAL_ENDS:
        if text.endswith(tok):
            text = text[:-len(tok)]
    text = THINK_RE.sub("", text)
    calls: list[dict] = []
    for idx, match in enumerate(TOOL_RE.finditer(text)):
        body = match.group(1).strip()
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            continue
        args = obj.get("arguments", {})
        arg_str = (args if isinstance(args, str)
                   else json.dumps(args))
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:10]}_{idx}",
            "type": "function",
            "function": {"name": str(obj["name"]),
                         "arguments": arg_str}})
    cleaned = TOOL_RE.sub("", text).strip()
    return ParsedReply(content=cleaned or None, tool_calls=calls)


@contextmanager
def gpu_trace(path: str):
    """A PyTorch Profiler Chrome trace of the block's GPU kernels
    (infra/kernel_table.py reads it). GPU activity only: the CPU
    ops of a few hundred decode steps would swamp the file."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        yield
    prof.export_chrome_trace(path)


def build_app(model, tok, model_name: str, max_model_len: int,
              enable_thinking: bool, api_key: str | None,
              profile_dir: str | None = None,
              profile_from: int = 0, profile_count: int = 0):
    """profile_dir: requests number profile_from up to
    profile_from + profile_count (from 0) each leave a GPU trace
    there; their timings include the profiler's overhead."""
    try:
        import torch
        sync_cuda = (torch.cuda.synchronize
                     if torch.cuda.is_available() else None)
        no_grad = torch.no_grad
    except ImportError:
        sync_cuda = None
        no_grad = nullcontext

    app = FastAPI()
    gen_lock = threading.Lock()
    counters = ServerCounters()

    def check_auth(req: Request) -> None:
        if not api_key:
            return
        hdr = req.headers.get("authorization", "")
        if hdr != f"Bearer {api_key}":
            raise HTTPException(status_code=401,
                                detail="unauthorized")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models(req: Request):
        check_auth(req)
        return {"object": "list",
                "data": [{"id": model_name, "object": "model"}]}

    @app.get("/metrics")
    def metrics(req: Request):
        check_auth(req)
        return PlainTextResponse(counters.prometheus())

    @app.post("/v1/chat/completions")
    def completions(body: dict, req: Request):
        check_auth(req)
        t_arrive = time.perf_counter()
        msgs = normalize_messages(body.get("messages") or [])
        tools = body.get("tools") or None
        temp = float(body.get("temperature") or 0.0)
        max_new = int(body.get("max_tokens") or 1024)
        kwargs: dict = {"tokenize": False,
                        "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if "Qwen3" in model_name:
            kwargs["enable_thinking"] = enable_thinking
        prompt = tok.apply_chat_template(msgs, **kwargs)
        ids = tok(prompt, return_tensors="pt",
                  add_special_tokens=False).input_ids
        p_len = int(ids.shape[1])
        if p_len >= max_model_len:
            msg = (f"This model's maximum context length is "
                   f"{max_model_len} tokens. Requested {p_len}.")
            return JSONResponse(status_code=400, content={
                "error": {"message": msg,
                          "type": "BadRequestError"}})
        budget = min(max_new, max_model_len - p_len)

        with gen_lock:
            t_start = time.perf_counter()
            queue_s = t_start - t_arrive
            step_times: list[float] = []
            t_fwd = [0.0]

            def pre_hook(_mod, _inp):
                if sync_cuda is not None:
                    sync_cuda()
                t_fwd[0] = time.perf_counter()

            def post_hook(_mod, _inp, _out):
                if sync_cuda is not None:
                    sync_cuda()
                step_times.append(time.perf_counter() - t_fwd[0])

            h1 = model.register_forward_pre_hook(pre_hook)
            h2 = model.register_forward_hook(post_hook)
            try:
                dev_ids = ids.to(model.device)
                gen_kw = {"max_new_tokens": budget,
                          "use_cache": True,
                          "pad_token_id": tok.eos_token_id}
                if temp > 0.0:
                    gen_kw.update(do_sample=True, temperature=temp)
                else:
                    gen_kw.update(do_sample=False)
                n = counters.requests
                traced = (profile_dir is not None and profile_from
                          <= n < profile_from + profile_count)
                tracer = (gpu_trace(os.path.join(
                    profile_dir, f"hf_req{n}.json.gz"))
                    if traced else nullcontext())
                with tracer, no_grad():
                    out = model.generate(dev_ids, **gen_kw)
            finally:
                h1.remove()
                h2.remove()
            t_done = time.perf_counter()

        new_ids = out[0][p_len:]
        g_len = len(new_ids)
        raw = tok.decode(new_ids, skip_special_tokens=False)
        parsed = parse_hermes_reply(raw)
        prefill_s = step_times[0] if step_times else 0.0
        decode_s = sum(step_times[1:])
        counters.record(queue_s, prefill_s, decode_s,
                        t_done - t_arrive, p_len, g_len)
        msg_out: dict = {"role": "assistant",
                         "content": parsed.content}
        if parsed.tool_calls:
            msg_out["tool_calls"] = parsed.tool_calls
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{"index": 0, "message": msg_out,
                         "finish_reason": parsed.finish_reason}],
            "usage": {"prompt_tokens": p_len,
                      "completion_tokens": g_len,
                      "total_tokens": p_len + g_len}}

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--max-model-len", type=int, default=40960)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--profile-dir", default=None,
                   help="write GPU kernel traces of some requests")
    p.add_argument("--profile-from", type=int, default=20,
                   help="first traced request (a long prompt)")
    p.add_argument("--profile-count", type=int, default=2)
    a, _ = p.parse_known_args()

    import torch
    import uvicorn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    key = os.environ.get("VLLM_API_KEY")
    if a.profile_dir:
        os.makedirs(a.profile_dir, exist_ok=True)
    app = build_app(model, tok, a.model, a.max_model_len,
                    a.enable_thinking, key, a.profile_dir,
                    a.profile_from, a.profile_count)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
