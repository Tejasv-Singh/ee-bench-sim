"""Task / Variant data model, variant generation, tolerance assignment and trap filtering."""

from __future__ import annotations

import cmath
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..graders.tolerance import propagate
from ..instruments.bench import Bench, ProbePoint
from ..instruments.spec import auto_range_is_stable, rng_for

SQRT3 = math.sqrt(3.0)

# ----------------------------------------------------------------------------- phasor helpers
ROT = cmath.rect(1.0, math.radians(120.0))  # the 'a' operator


def polar(mag: float, deg: float) -> complex:
    return cmath.rect(mag, math.radians(deg))


def angle_deg(z: complex) -> float:
    return math.degrees(cmath.phase(z))


def lag_deg(v: complex, i: complex) -> float:
    """Angle by which current i lags voltage v, wrapped to (-180, 180]."""
    return (angle_deg(v) - angle_deg(i) + 180.0) % 360.0 - 180.0


def abc(phase_a: complex) -> tuple[complex, complex, complex]:
    """Positive-sequence set from the phase-A phasor (A-B-C rotation)."""
    return phase_a, phase_a / ROT, phase_a * ROT


# ----------------------------------------------------------------------------- data model
@dataclass(frozen=True)
class QuantitySpec:
    key: str
    description: str
    unit: str  # unit the grader converts to (pint string; "" = dimensionless)
    report_unit: str  # unit suggested to the model
    kind: str = "relative"  # "relative" (margin is a fraction of truth) or "absolute" (power factor)
    direction: bool = False  # needs a lagging/leading flag
    forbidden_unit_patterns: tuple[str, ...] = ()  # regexes of units with the right dimension but wrong meaning


@dataclass(frozen=True)
class ReadingSpec:
    key: str
    instrument: str
    mode: str
    probe: str
    field: str = "reading"  # analyzer: V, I, P, Q, PF, PHASE
    range: str = "auto"


@dataclass
class Method:
    name: str
    readings: list[ReadingSpec]
    compute: Callable[[dict[str, float]], dict[str, float]]
    direction: Callable[[dict[str, float]], dict[str, str]] | None = None
    description: str = ""


@dataclass
class Trap:
    tag: str
    value: float
    note: str
    required: bool = False  # variant is rejected if a required trap cannot be told apart from the truth


@dataclass
class Variant:
    task_id: str
    seed: int
    prompt: str
    probe_points: list[ProbePoint]
    quantities: list[QuantitySpec]
    truth: dict[str, float]
    truth_direction: dict[str, str]
    methods: list[Method]  # methods[0] is what the reference solver does
    traps: dict[str, list[Trap]]
    hidden: dict  # circuit parameters, for logs and debugging; never shown to the model
    valid: bool = True
    invalid_reason: str = ""
    tolerance: dict[str, float] = field(default_factory=dict)
    tolerance_by_method: dict[str, dict[str, float]] = field(default_factory=dict)
    dropped_traps: dict[str, list[str]] = field(default_factory=dict)

    def make_bench(self, max_tool_calls: int = 20) -> Bench:
        return Bench(self.probe_points, seed=self.seed, task_id=self.task_id, max_tool_calls=max_tool_calls)

    def quantity(self, key: str) -> QuantitySpec:
        return next(q for q in self.quantities if q.key == key)

    def trap_window(self, key: str, trap_value: float) -> float:
        """Matching window around a trap value: the truth's tolerance, scaled for relative quantities."""
        q = self.quantity(key)
        t = self.tolerance[key]
        if q.kind == "absolute":
            return t
        return t * abs(trap_value) / abs(self.truth[key])

    def summary(self) -> dict:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "truth": self.truth,
            "truth_direction": self.truth_direction,
            "tolerance": self.tolerance,
            "hidden": self.hidden,
            "traps": {k: [(t.tag, t.value, t.note) for t in v] for k, v in self.traps.items()},
        }


MARGIN_RELATIVE = 0.01
MARGIN_ABSOLUTE = 0.005


def generic_traps(t: float) -> list[Trap]:
    return [
        Trap("sqrt3_line_phase", t * SQRT3, "x sqrt(3): line/phase quantity confusion", True),
        Trap("sqrt3_line_phase", t / SQRT3, "/ sqrt(3): line/phase quantity confusion", True),
        Trap("per_phase_vs_total", t * 3, "x 3: per-phase vs three-phase total", True),
        Trap("per_phase_vs_total", t / 3, "/ 3: per-phase vs three-phase total", True),
        Trap("unit_prefix", t * 1000, "x 1000: SI prefix slip", False),
        Trap("unit_prefix", t / 1000, "/ 1000: SI prefix slip", False),
    ]


# ----------------------------------------------------------------------------- task base
class Task(ABC):
    task_id: str = ""
    title: str = ""
    max_attempts: int = 5000

    @abstractmethod
    def sample_params(self, rng: np.random.Generator, seed: int) -> dict: ...

    @abstractmethod
    def build(self, params: dict, seed: int) -> Variant: ...

    def generate(self, seed: int) -> Variant:
        for attempt in range(self.max_attempts):
            rng = np.random.default_rng(rng_for("params", self.task_id, seed, attempt).integers(0, 2**63))
            v = self.build(self.sample_params(rng, seed), seed)
            v.hidden["generation_attempt"] = attempt
            if v.valid and finalize(v):
                return v
        raise RuntimeError(f"{self.task_id}: no valid variant for seed {seed}")


def finalize(v: Variant) -> bool:
    """Assign tolerances and filter traps. Returns False if the variant must be resampled."""
    bench = v.make_bench()
    tol: dict[str, float] = {q.key: 0.0 for q in v.quantities}
    for m in v.methods:
        # Readings that an autoranging meter might take on different ranges would break the
        # error model's gain-sharing assumption; such variants are resampled.
        for rs in m.readings:
            u = bench.uncertainty(rs.instrument, rs.mode, rs.probe, rs.field, rs.range)
            if rs.range == "auto" and rs.field not in ("PF", "PHASE", "P", "Q"):
                ranges, acc = bench.ranges_for(rs.instrument, rs.mode, rs.field)
                if not auto_range_is_stable(u.true, ranges, acc):
                    v.invalid_reason = f"unstable autorange for {rs.key}"
                    return False
        f0, t = propagate(bench, m)
        for q in v.quantities:
            # Self-check: every accepted method must reproduce the truth from noise-free readings.
            if not math.isclose(f0[q.key], v.truth[q.key], rel_tol=1e-6, abs_tol=1e-9):
                raise AssertionError(f"{v.task_id} seed {v.seed}: method {m.name} gives {f0[q.key]} "
                                     f"for {q.key}, truth {v.truth[q.key]}")
            tol[q.key] = max(tol[q.key], t[q.key])
        v.tolerance_by_method[m.name] = t
    for q in v.quantities:
        margin = MARGIN_ABSOLUTE if q.kind == "absolute" else MARGIN_RELATIVE * abs(v.truth[q.key])
        tol[q.key] += margin
    v.tolerance = tol

    # Trap filtering: a trap must sit outside the truth band, and traps with different tags must
    # not overlap each other, otherwise tagging would be ambiguous.
    for q in v.quantities:
        key, t = q.key, v.truth[q.key]
        kept: list[Trap] = []
        dropped: list[str] = []
        for trap in v.traps.get(key, []):
            if q.kind == "absolute" and not (0.0 <= trap.value <= 1.0):
                continue  # not a possible power factor
            w = v.trap_window(key, trap.value)
            clash_truth = abs(trap.value - t) <= tol[key] + w
            clash_other = any(
                k.tag != trap.tag and abs(k.value - trap.value) <= w + v.trap_window(key, k.value) for k in kept
            )
            if clash_truth or clash_other:
                if trap.required:
                    v.invalid_reason = f"required trap {trap.tag} ({trap.note}) not separable for {key}"
                    return False
                dropped.append(f"{trap.tag}: {trap.note}")
                continue
            kept.append(trap)
        v.traps[key] = kept
        if dropped:
            v.dropped_traps[key] = dropped
    return True


def answer_format_block(quantities: list[QuantitySpec]) -> str:
    lines = ["Report these quantities:"]
    example = []
    for q in quantities:
        extra = ' and "direction": "lagging" or "leading"' if q.direction else ""
        lines.append(f'- "{q.key}": {q.description} (report in {q.report_unit or "dimensionless"}){extra}')
        d = ', "direction": "lagging"' if q.direction else ""
        example.append(f'"{q.key}": {{"value": <number>, "unit": "{q.report_unit or "dimensionless"}"{d}}}')
    lines.append("")
    lines.append("Final answer format (a single JSON object, nothing else in that message):")
    lines.append('{"answers": {' + ", ".join(example) + "}}")
    return "\n".join(lines)
