"""Deterministic reference agent. Uses the same tool API as a model (through Bench.call, so the same
budget and validation apply), measures what the task's primary method needs, and computes the answer
with that method. It must pass every seed; if it ever fails, the task or the grader is wrong.

`mistake` lets tests inject one specific engineering error into the computation (same readings),
to check that the error-signature tagger recognises it.
"""

from __future__ import annotations

import json
from typing import Callable

from ..instruments.bench import parse_display
from ..tasks.base import Method, Variant


def take_readings(bench, method: Method) -> dict[str, float]:
    bench.call("list_instruments", {})
    bench.call("list_probe_points", {})
    current: dict[str, tuple] = {}
    x: dict[str, float] = {}
    for rs in method.readings:
        cfg = (rs.mode, rs.range)
        if current.get(rs.instrument) != cfg:
            r = bench.call("configure", {"instrument": rs.instrument, "mode": rs.mode, "range": rs.range})
            if not r["ok"]:
                raise RuntimeError(r["error"])
            current[rs.instrument] = cfg
        r = bench.call("measure", {"instrument": rs.instrument, "probe_point": rs.probe})
        if not r["ok"]:
            raise RuntimeError(r["error"])
        disp = r["readings"][rs.field] if "readings" in r else r["reading"]
        x[rs.key] = parse_display(disp)
    return x


def solve(variant: Variant, method_index: int = 0, max_tool_calls: int = 20,
          mistake: Callable[[Variant, dict, dict], dict] | None = None) -> tuple[str, dict, object]:
    """Run the reference agent. Returns (final_answer_text, readings, bench)."""
    bench = variant.make_bench(max_tool_calls)
    method = variant.methods[method_index]
    x = take_readings(bench, method)
    values = method.compute(x)
    dirs = method.direction(x) if method.direction else {}
    answers = {}
    for q in variant.quantities:
        a = {"value": values[q.key], "unit": q.unit if q.unit else "dimensionless"}
        if q.direction:
            a["direction"] = dirs[q.key]
        answers[q.key] = a
    if mistake is not None:
        answers = mistake(variant, x, answers)
    return json.dumps({"answers": answers}), x, bench
