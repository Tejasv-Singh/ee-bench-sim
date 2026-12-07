"""Parse a final answer, convert units, compare to truth within tolerance, tag wrong answers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from ..tasks.base import Variant
from ..units import UnitParseError, WrongDimension, convert
from .signatures import match_signature


@dataclass
class QuantityGrade:
    key: str
    status: str  # correct | wrong | wrong_dimension | missing | format_error
    value: float | None = None  # converted to the grading unit
    truth: float | None = None
    tolerance: float | None = None
    tag: str | None = None  # error signature for wrong answers
    detail: str = ""


@dataclass
class Grade:
    passed: bool
    status: str  # pass | fail | format_error | no_answer | limit_exceeded
    quantities: list[QuantityGrade] = field(default_factory=list)

    @property
    def tags(self) -> list[str]:
        return [q.tag for q in self.quantities if q.tag]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = self.tags
        return d


def extract_json(text: str) -> dict:
    """Find the answer object in a model's final message (tolerates code fences and prose)."""
    if not text or not text.strip():
        raise ValueError("empty final message")
    t = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    first = None
    for i, ch in enumerate(t):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(t[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "answers" in obj:
                return obj
            first = first or obj
    if first is not None:
        return first
    raise ValueError("no JSON object found in final message")


def grade_answer(variant: Variant, final_text: str | None) -> Grade:
    if final_text is None:
        return Grade(False, "no_answer")
    try:
        obj = extract_json(final_text)
    except ValueError as e:
        return Grade(False, "format_error", [QuantityGrade(q.key, "format_error", detail=str(e))
                                             for q in variant.quantities])
    answers = obj.get("answers", obj) if isinstance(obj, dict) else {}
    out = []
    for q in variant.quantities:
        truth, tol = variant.truth[q.key], variant.tolerance[q.key]
        g = QuantityGrade(q.key, "missing", truth=truth, tolerance=tol)
        a = answers.get(q.key) if isinstance(answers, dict) else None
        if not isinstance(a, dict) or "value" not in a:
            g.detail = "quantity missing or not an object with 'value'"
            out.append(g)
            continue
        try:
            v = convert(a.get("value"), a.get("unit"), q.unit, q.forbidden_unit_patterns)
        except WrongDimension as e:
            g.status, g.tag, g.detail = "wrong_dimension", "wrong_dimension", str(e)
            out.append(g)
            continue
        except UnitParseError as e:
            g.status, g.detail = "format_error", str(e)
            out.append(g)
            continue
        if q.direction:
            d = str(a.get("direction", "")).strip().lower()
            d = {"lag": "lagging", "lead": "leading", "inductive": "lagging", "capacitive": "leading"}.get(d, d)
            if d not in ("lagging", "leading"):
                g.status, g.value, g.detail = "format_error", v, "missing or invalid 'direction'"
                out.append(g)
                continue
            v = abs(v)
            g.value = v
            magnitude_ok = abs(v - truth) <= tol
            if magnitude_ok and d == variant.truth_direction[q.key]:
                g.status = "correct"
            elif magnitude_ok:
                g.status, g.tag, g.detail = "wrong", "pf_sign_convention", f"said {d}"
            else:
                g.status = "wrong"
                g.tag, g.detail = match_signature(variant, q.key, v)
            out.append(g)
            continue
        g.value = v
        if abs(v - truth) <= tol:
            g.status = "correct"
        else:
            g.status = "wrong"
            g.tag, g.detail = match_signature(variant, q.key, v)
        out.append(g)
    passed = all(x.status == "correct" for x in out)
    status = "pass" if passed else ("format_error" if all(x.status == "format_error" for x in out) else "fail")
    return Grade(passed, status, out)
