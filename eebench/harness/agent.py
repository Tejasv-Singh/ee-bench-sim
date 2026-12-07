"""Tool-calling episode loop against any OpenAI-compatible chat-completions endpoint (OpenRouter by default)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .. import BENCH_VERSION
from ..graders.grade import Grade, grade_answer
from ..instruments.bench import EpisodeLimitExceeded
from ..tasks.base import Variant
from .tools import SYSTEM_PROMPT, TOOLS


class QuotaExhausted(Exception):
    """The provider's daily free-request quota is used up. The run stops and can be resumed later."""


class ProviderError(Exception):
    """Repeated API failures that are not the model's fault. The episode is not recorded."""


@dataclass
class EpisodeConfig:
    max_tool_calls: int = 20
    max_total_tokens: int = 60000  # completion tokens over the whole episode (reasoning included)
    # No separate per-reply cap below the episode budget: reasoning models spend most tokens on the final
    # calculation, and cutting that off would grade the harness, not the model.
    max_tokens_per_call: int = 60000
    max_turns: int = 40
    temperature: float = 0.0
    min_seconds_between_requests: float = 3.2  # free tier: 20 requests/minute
    max_retries: int = 6
    extra_body: dict = field(default_factory=dict)


class RateLimiter:
    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self):
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()


def _is_daily_quota(err: Exception) -> bool:
    s = str(err).lower()
    return "per-day" in s or "per day" in s or "free-models-per-day" in s or "daily" in s


def _create(client, limiter: RateLimiter, cfg: EpisodeConfig, **kwargs):
    """chat.completions.create with pacing and retries. Raises QuotaExhausted / ProviderError."""
    import openai

    delay = 5.0
    last_err = None
    for attempt in range(cfg.max_retries):
        limiter.wait()
        try:
            resp = client.chat.completions.create(**kwargs)
        except openai.RateLimitError as e:
            if _is_daily_quota(e):
                raise QuotaExhausted(str(e)) from e
            # Upstream provider busy. Every retry still costs one request of the daily free quota, so
            # wait long and give up early rather than burn the quota.
            last_err = e
            if "provider returned error" in str(e).lower():
                delay = max(delay, 60.0)
                if attempt >= 2:
                    break
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            last_err = e
        except openai.APIStatusError as e:
            if e.status_code == 402:
                raise ProviderError(f"402 payment required (refusing to spend): {e}") from e
            if e.status_code in (408, 409, 425, 502, 503, 504):
                last_err = e
            else:
                raise ProviderError(str(e)) from e
        else:
            if getattr(resp, "choices", None):
                return resp
            last_err = RuntimeError(f"empty response: {getattr(resp, 'model_extra', resp)}")
        time.sleep(delay)
        delay = min(delay * 2, 120)
    raise ProviderError(f"giving up after {cfg.max_retries} attempts: {last_err}")


def run_episode(client, model: str, variant: Variant, cfg: EpisodeConfig | None = None,
                limiter: RateLimiter | None = None) -> dict:
    """Run one episode and return the JSONL record."""
    cfg = cfg or EpisodeConfig()
    limiter = limiter or RateLimiter(cfg.min_seconds_between_requests)
    bench = variant.make_bench(cfg.max_tool_calls)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_tool_calls=cfg.max_tool_calls)},
        {"role": "user", "content": variant.prompt},
    ]
    steps: list[dict] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost": 0.0, "requests": 0}
    status, final_text, end_reason = None, None, ""
    t0 = time.time()

    for _turn in range(cfg.max_turns):
        remaining = cfg.max_total_tokens - usage["completion_tokens"]
        if remaining <= 0:
            status, end_reason = "limit_exceeded", "token budget exhausted"
            break
        resp = _create(client, limiter, cfg, model=model, messages=messages, tools=TOOLS, tool_choice="auto",
                       temperature=cfg.temperature, max_tokens=min(cfg.max_tokens_per_call, remaining),
                       extra_body=cfg.extra_body or None)
        usage["requests"] += 1
        u = getattr(resp, "usage", None)
        if u is not None:
            usage["prompt_tokens"] += u.prompt_tokens or 0
            usage["completion_tokens"] += u.completion_tokens or 0
            details = getattr(u, "completion_tokens_details", None)
            usage["reasoning_tokens"] += (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
            usage["cost"] += float((getattr(u, "model_extra", None) or {}).get("cost") or 0.0)
        choice = resp.choices[0]
        msg = choice.message
        text = msg.content or ""
        calls = list(msg.tool_calls or [])
        steps.append({"type": "assistant", "content": text, "finish_reason": choice.finish_reason,
                      "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments} for c in calls]})
        assistant_msg = {"role": "assistant", "content": text}
        if calls:
            assistant_msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}} for c in calls]
        messages.append(assistant_msg)
        if not calls:
            if choice.finish_reason == "length":
                status, end_reason = "limit_exceeded", "response truncated by token limit"
                final_text = text
            else:
                final_text = text
            break
        limit_hit = False
        for c in calls:
            try:
                args = json.loads(c.function.arguments) if c.function.arguments else {}
            except json.JSONDecodeError:
                args = c.function.arguments  # Bench reports 'arguments must be a JSON object'
            try:
                result = bench.call(c.function.name, args)
            except EpisodeLimitExceeded as e:
                result = {"ok": False, "error": str(e)}
                limit_hit = True
            steps.append({"type": "tool", "name": c.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})
            if limit_hit:
                break
        if limit_hit:
            status, end_reason = "limit_exceeded", f"more than {cfg.max_tool_calls} tool calls"
            break
    else:
        status, end_reason = "limit_exceeded", f"more than {cfg.max_turns} turns"

    if status == "limit_exceeded":
        grade = Grade(False, "limit_exceeded")
    else:
        grade = grade_answer(variant, final_text)
        status = grade.status
    return {
        "bench_version": BENCH_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "task_id": variant.task_id,
        "seed": variant.seed,
        "status": status,
        "passed": grade.passed,
        "end_reason": end_reason,
        "tool_calls_used": bench.tool_calls,
        "final_text": final_text,
        "grade": grade.to_dict(),
        "tags": grade.tags,
        "truth": variant.truth,
        "truth_direction": variant.truth_direction,
        "tolerance": variant.tolerance,
        "usage": usage,
        "config": {"max_tool_calls": cfg.max_tool_calls, "max_total_tokens": cfg.max_total_tokens,
                   "max_tokens_per_call": cfg.max_tokens_per_call, "temperature": cfg.temperature},
        "wall_seconds": round(time.time() - t0, 1),
        "steps": steps,
    }
