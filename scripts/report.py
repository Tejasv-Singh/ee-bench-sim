"""Build REPORT.md from the JSONL episode logs. Every number in the report comes from the logs.

  python scripts/report.py [runs/*.jsonl ...]
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eebench import BENCH_VERSION  # noqa: E402
from eebench.graders.signatures import TAGS  # noqa: E402
from eebench.tasks import TASKS  # noqa: E402

TASK_SHORT = {"t1_three_phase_power": "T1 3-phase power", "t2_per_unit_transformer": "T2 per-unit",
              "t3_fault_current": "T3 fault current"}


def load(paths: list[Path]) -> list[dict]:
    recs = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("bench_version") == BENCH_VERSION:
                    recs.append(r)
    return recs


def results_table(recs):
    models = sorted({r["model"] for r in recs}, key=lambda m: (m == "reference-solver", m))
    by = defaultdict(list)
    for r in recs:
        by[(r["model"], r["task_id"])].append(r)
    head = "| Model | " + " | ".join(TASK_SHORT[t] for t in TASKS) + " | Overall |"
    lines = [head, "|" + "---|" * (len(TASKS) + 2)]
    for m in models:
        cells, tp, tn = [], 0, 0
        for t in TASKS:
            rs = by[(m, t)]
            p = sum(r["passed"] for r in rs)
            tp, tn = tp + p, tn + len(rs)
            cells.append(f"{p}/{len(rs)}" if rs else "-")
        lines.append(f"| `{m}` | " + " | ".join(cells) + f" | **{tp}/{tn}** ({100 * tp / max(tn, 1):.0f}%) |")
    return "\n".join(lines), models


def status_table(recs, models):
    statuses = ["pass", "fail", "format_error", "no_answer", "limit_exceeded"]
    lines = ["| Model | " + " | ".join(statuses) + " | API requests | Reported cost (USD) |",
             "|" + "---|" * (len(statuses) + 3)]
    for m in models:
        rs = [r for r in recs if r["model"] == m]
        c = Counter(r["status"] for r in rs)
        req = sum(r.get("usage", {}).get("requests", 0) for r in rs)
        cost = sum(r.get("usage", {}).get("cost", 0.0) for r in rs)
        lines.append(f"| `{m}` | " + " | ".join(str(c.get(s, 0)) for s in statuses) + f" | {req} | {cost:.4f} |")
    return "\n".join(lines)


def tag_table(recs, models):
    counts = {m: Counter() for m in models}
    per_task = {m: defaultdict(Counter) for m in models}
    for r in recs:
        for q in r.get("grade", {}).get("quantities", []):
            if q.get("tag"):
                counts[r["model"]][q["tag"]] += 1
                per_task[r["model"]][q["tag"]][r["task_id"]] += 1
    used = [t for t in TAGS if any(counts[m][t] for m in models)]
    if not used:
        return "_No wrong answers recorded._"
    lines = ["| Error tag | " + " | ".join(f"`{m}`" for m in models) + " |", "|" + "---|" * (len(models) + 1)]
    for t in used:
        cells = []
        for m in models:
            n = counts[m][t]
            where = ", ".join(f"{TASK_SHORT[k].split()[0]}:{v}" for k, v in sorted(per_task[m][t].items()))
            cells.append(f"{n} ({where})" if n else "0")
        lines.append(f"| `{t}` | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Counts are per graded quantity (Task 1 grades two quantities per episode). "
                 "Episodes that ended without a gradable answer (format error, tool/token limit) carry no tag.")
    return "\n".join(lines)


def excerpt(r: dict, max_tool_lines: int = 14) -> str:
    lines = [f"**`{r['model']}` · {r['task_id']} · seed {r['seed']} · status `{r['status']}`**", "", "```text"]
    n = 0
    for s in r["steps"]:
        if s["type"] == "assistant" and s.get("content", "").strip() and s.get("tool_calls"):
            thought = " ".join(s["content"].split())
            lines.append(f"  model: {thought[:300]}{'...' if len(thought) > 300 else ''}")
        if s["type"] == "tool" and s["name"] in ("measure", "configure"):
            res = s["result"]
            if s["name"] == "measure" and res.get("ok"):
                val = res.get("reading") or {k: res["readings"][k] for k in ("V", "I", "P", "PF", "PHASE")}
                lines.append(f"  measure {res['instrument']} @ '{res['probe_point']}' -> {val} {res.get('unit', '')}")
            elif not res.get("ok"):
                lines.append(f"  {s['name']}({s['args']}) -> ERROR: {res.get('error', '')[:120]}")
            n += 1
            if n >= max_tool_lines:
                lines.append("  ...")
                break
    final = " ".join((r.get("final_text") or "").split())
    lines.append(f"  final answer: {final[:400]}")
    lines.append("```")
    for q in r["grade"]["quantities"]:
        if q["status"] != "correct":
            lines.append(f"- `{q['key']}`: answered {q['value']!r}, truth {q['truth']:.6g} ± {q['tolerance']:.3g} "
                         f"→ **{q['status']}**, tag `{q.get('tag')}`" + (f" ({q['detail']})" if q.get("detail") else ""))
    return "\n".join(lines)


def pick_excerpts(recs, k=3):
    chosen, seen = [], set()
    fails = [r for r in recs if r["model"] != "reference-solver" and not r["passed"] and r.get("tags")]
    order = sorted(fails, key=lambda r: ("untagged" in r["tags"], r["task_id"], r["model"], r["seed"]))
    for r in order:
        key = (tuple(sorted(set(r["tags"]))), r["task_id"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(r)
        if len(chosen) == k:
            break
    return chosen


def main(argv):
    paths = [Path(a) for a in argv] or sorted((ROOT / "runs").glob("*.jsonl"))
    recs = load(paths)
    model_recs = [r for r in recs if r["model"] != "reference-solver"]
    res, models = results_table(recs)
    out = [
        "# ee-bench-sim — results report",
        "",
        f"Benchmark version {BENCH_VERSION}. Generated by `scripts/report.py` from: "
        + ", ".join(f"`{p.relative_to(ROOT) if p.is_absolute() else p}`" for p in paths) + ". "
        "Every number below is computed from those logs.",
        "",
        "## Results (episodes passed / run)",
        "",
        res,
        "",
        "An episode passes only if every requested quantity is within tolerance (and, for power factor, the "
        "lagging/leading direction is right). `reference-solver` is the deterministic reference agent; it is "
        "the check that each task and its grader are consistent, not a competitor.",
        "",
        "## Episode outcomes",
        "",
        status_table(recs, models),
        "",
        "## Error signatures",
        "",
        tag_table(recs, models),
        "",
        "## Trajectory excerpts",
        "",
    ]
    picks = pick_excerpts(recs)
    if not model_recs:
        out.append("_No model episodes recorded yet. Run the harness (see README) and re-generate this report._")
    elif not picks:
        out.append("_No tagged failures recorded._")
    else:
        out.append("<!-- ANNOTATIONS: written by hand after reading the logs; the excerpts themselves are generated -->")
        for r in picks:
            out += ["", excerpt(r)]
    out += ["", Path(ROOT / "scripts" / "limitations.md").read_text(encoding="utf-8").strip(), ""]
    (ROOT / "REPORT.md").write_text("\n".join(out), encoding="utf-8")
    print(f"REPORT.md written ({len(recs)} episodes, {len(model_recs)} model episodes)")


if __name__ == "__main__":
    main(sys.argv[1:])
