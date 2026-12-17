"""Run tasks x seeds x models and append one JSONL record per episode.

Zero-spend by default: on OpenRouter only model ids ending in ':free' are accepted, every request asks
OpenRouter to report its cost, and the run aborts if any episode reports a non-zero cost.

Resumable: episodes already present in the output file are skipped, so a run stopped by the free daily
quota can simply be started again the next day with the same command.

Examples
  python -m eebench.harness.run --reference                      # reference solver, no API calls
  python -m eebench.harness.run --check-quota                    # show today's free-request allowance
  python -m eebench.harness.run --models nvidia/nemotron-3.5-lightning:free --seeds 0-4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from .. import BENCH_VERSION
from ..graders.grade import grade_answer
from ..reference.solver import solve
from ..tasks import TASKS
from .agent import EpisodeConfig, ProviderError, QuotaExhausted, RateLimiter, run_episode

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OUT = Path("runs") / "results.jsonl"


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def done_keys(path: Path) -> set[tuple]:
    keys = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["model"], r["task_id"], r["seed"], r.get("bench_version")))
    return keys


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def check_quota(base_url: str, key: str) -> dict:
    req = urllib.request.Request(base_url.rstrip("/") + "/key", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def reference_record(task_id: str, seed: int) -> dict:
    v = TASKS[task_id].generate(seed)
    text, _, bench = solve(v)
    g = grade_answer(v, text)
    return {"bench_version": BENCH_VERSION, "model": "reference-solver", "task_id": task_id, "seed": seed,
            "status": g.status, "passed": g.passed, "tool_calls_used": bench.tool_calls, "final_text": text,
            "grade": g.to_dict(), "tags": g.tags, "truth": v.truth, "tolerance": v.tolerance,
            "usage": {"requests": 0, "cost": 0.0},
            "steps": [{"type": "tool", "name": h["tool"], "args": h["args"], "result": h["result"]}
                      for h in bench.history]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--base-url", default=os.environ.get("EEBENCH_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--allow-paid", action="store_true", help="allow model ids without ':free' (costs money)")
    ap.add_argument("--max-tool-calls", type=int, default=20)
    ap.add_argument("--max-total-tokens", type=int, default=60000)
    ap.add_argument("--reference", action="store_true", help="run the reference solver instead of models")
    ap.add_argument("--check-quota", action="store_true")
    args = ap.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    unknown = [t for t in args.tasks if t not in TASKS]
    if unknown:
        ap.error(f"unknown tasks {unknown}; choose from {list(TASKS)}")
    done = done_keys(args.out)

    if args.reference:
        n = 0
        for tid in args.tasks:
            for s in seeds:
                if ("reference-solver", tid, s, BENCH_VERSION) in done:
                    continue
                rec = reference_record(tid, s)
                append(args.out, rec)
                n += 1
                print(f"reference {tid} seed {s}: {rec['status']}")
        print(f"wrote {n} reference episodes to {args.out}")
        return 0

    key = os.environ.get(args.api_key_env)
    if not key:
        print(f"Set {args.api_key_env} first (a free OpenRouter key works; no credits needed).", file=sys.stderr)
        return 2
    is_openrouter = "openrouter.ai" in args.base_url
    if args.check_quota:
        if not is_openrouter:
            print("--check-quota is only available on OpenRouter", file=sys.stderr)
            return 2
        info = check_quota(args.base_url, key).get("data", {})
        for k in ("is_free_tier", "free_model_daily_requests", "limit", "limit_remaining", "usage"):
            print(f"{k}: {info.get(k)}")
        return 0
    if not args.models:
        ap.error("--models is required (or use --reference)")
    if is_openrouter and not args.allow_paid:
        paid = [m for m in args.models if not m.endswith(":free")]
        if paid:
            print(f"Refusing non-free models {paid} (zero-spend mode). Use ':free' ids or --allow-paid.",
                  file=sys.stderr)
            return 2

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=key)
    cfg = EpisodeConfig(max_tool_calls=args.max_tool_calls, max_total_tokens=args.max_total_tokens,
                        extra_body={"usage": {"include": True}} if is_openrouter else {})
    limiter = RateLimiter(cfg.min_seconds_between_requests)
    # Interleave (seed -> task -> model) so a quota-limited day still yields a balanced comparison.
    todo = [(m, t, s) for s in seeds for t in args.tasks for m in args.models
            if (m, t, s, BENCH_VERSION) not in done]
    print(f"{len(todo)} episodes to run ({len(args.models) * len(args.tasks) * len(seeds) - len(todo)} already done)")
    unavailable: set[str] = set()
    recorded = 0
    for i, (m, t, s) in enumerate(todo, 1):
        if m in unavailable:
            continue
        v = TASKS[t].generate(s)
        try:
            rec = run_episode(client, m, v, cfg, limiter)
        except QuotaExhausted as e:
            print(f"\nDaily free quota exhausted after {recorded} new recorded episodes. Re-run the same command later to "
                  f"resume.\n  ({e})")
            return 3
        except ProviderError as e:
            # Don't keep spending quota on an endpoint that is down; its episodes stay pending.
            unavailable.add(m)
            print(f"[{i}/{len(todo)}] {m} {t} seed {s}: provider error, not recorded; skipping {m} for the rest "
                  f"of this session: {e}")
            continue
        append(args.out, rec)
        recorded += 1
        print(f"[{i}/{len(todo)}] {m} {t} seed {s}: {rec['status']} tags={rec['tags']} "
              f"calls={rec['tool_calls_used']} requests={rec['usage']['requests']}")
        if rec["usage"].get("cost", 0.0) > 0:
            print(f"ABORT: provider reported a non-zero cost ({rec['usage']['cost']}).", file=sys.stderr)
            return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
