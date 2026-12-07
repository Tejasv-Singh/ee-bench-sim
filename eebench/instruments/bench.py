"""The Bench: the only interface a model (or the reference solver) has to the hidden circuit.

Tools: list_instruments(), list_probe_points(), configure(instrument, mode, range),
measure(instrument, probe_point). Every call, valid or not, counts against the tool-call budget.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .devices import ANALYZER, CONDUCTOR, INSTRUMENT_NAMES, METERS, POWER, SERIES, VOLTAGE
from .spec import Accuracy, Range, auto_range, format_reading, simulated_value

TOOL_ARGS = {
    "list_instruments": (),
    "list_probe_points": (),
    "configure": ("instrument", "mode", "range"),
    "measure": ("instrument", "probe_point"),
}


class BenchError(Exception):
    """Invalid tool call. Reported back to the caller as {"ok": false, "error": ...}."""


class EpisodeLimitExceeded(Exception):
    """The tool-call budget is exhausted. Ends the episode as a failure."""


@dataclass(frozen=True)
class ProbePoint:
    name: str
    kind: str  # VOLTAGE | CONDUCTOR | SERIES | POWER
    description: str
    # VOLTAGE/CONDUCTOR/SERIES: true RMS magnitude (float).
    # POWER: (V_rms, I_rms, phase_deg) where phase_deg is the angle by which I lags V.
    value: Any

    def public(self) -> dict:
        who = {
            VOLTAGE: "dmm (voltage modes)",
            CONDUCTOR: "clamp_meter",
            SERIES: "dmm (current modes)",
            POWER: "power_analyzer",
        }[self.kind]
        return {"name": self.name, "kind": self.kind, "description": self.description, "instruments": who}


@dataclass(frozen=True)
class Uncertainty:
    """What the tolerance propagation needs to know about one reading."""

    true: float
    pct: float  # systematic (gain) part, percent of reading
    rand: float  # random part (counts x resolution), absolute
    group: tuple  # readings sharing a group share the same gain error


def _parse_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


class Bench:
    def __init__(self, probe_points: list[ProbePoint], seed: int, task_id: str, max_tool_calls: int = 20):
        self.probes = {p.name: p for p in probe_points}
        self.seed = seed
        self.task_id = task_id
        self.max_tool_calls = max_tool_calls
        self.tool_calls = 0
        self.config: dict[str, dict] = {}
        self._samples: Counter = Counter()
        self.history: list[dict] = []

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: Any) -> dict:
        if self.tool_calls >= self.max_tool_calls:
            raise EpisodeLimitExceeded(f"tool-call budget of {self.max_tool_calls} exhausted")
        self.tool_calls += 1
        try:
            if name not in TOOL_ARGS:
                raise BenchError(f"unknown tool '{name}'. Available tools: {', '.join(TOOL_ARGS)}")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                raise BenchError("tool arguments must be a JSON object")
            expected = TOOL_ARGS[name]
            missing = [k for k in expected if k not in args]
            extra = [k for k in args if k not in expected]
            if missing or extra:
                raise BenchError(
                    f"{name} takes arguments {list(expected) or 'none'}; "
                    + (f"missing {missing}. " if missing else "")
                    + (f"unexpected {extra}." if extra else "")
                )
            for k in expected:
                if not isinstance(args[k], str):
                    raise BenchError(f"argument '{k}' must be a string")
            result = {"ok": True, **getattr(self, name)(**args)}
        except BenchError as e:
            result = {"ok": False, "error": str(e)}
        result["tool_calls_used"] = self.tool_calls
        result["tool_calls_remaining"] = self.max_tool_calls - self.tool_calls
        self.history.append({"tool": name, "args": args, "result": result})
        return result

    # ------------------------------------------------------------------ tools
    def list_instruments(self) -> dict:
        return {"instruments": [METERS["dmm"].describe(), METERS["clamp_meter"].describe(), ANALYZER.describe()]}

    def list_probe_points(self) -> dict:
        return {"probe_points": [p.public() for p in self.probes.values()]}

    def configure(self, instrument: str, mode: str, range: str) -> dict:  # noqa: A002 - tool API name
        inst = self._instrument(instrument)
        mode_u = mode.strip().upper()
        if inst == ANALYZER.name:
            if mode_u != ANALYZER.mode:
                raise BenchError(f"power_analyzer has a single mode 'POWER' (got '{mode}')")
            vr, ir = self._parse_analyzer_range(range)
            self.config[inst] = {"mode": "POWER", "v_range": vr, "i_range": ir}
            label = f"{vr.label if vr else 'auto'} / {ir.label if ir else 'auto'}"
            return {"instrument": inst, "mode": "POWER", "range": label}
        spec = METERS[inst]
        if mode_u not in spec.modes:
            raise BenchError(f"{inst} has no mode '{mode}'. Valid modes: {', '.join(spec.modes)}")
        m = spec.modes[mode_u]
        r = self._parse_range(range, m.ranges, m.unit, inst, mode_u)
        self.config[inst] = {"mode": mode_u, "range": r}
        return {"instrument": inst, "mode": mode_u, "range": r.label if r else "auto"}

    def measure(self, instrument: str, probe_point: str) -> dict:
        inst = self._instrument(instrument)
        probe = self._probe(probe_point)
        if inst not in self.config:
            raise BenchError(f"{inst} is not configured. Call configure(instrument, mode, range) first.")
        cfg = self.config[inst]
        if inst == ANALYZER.name:
            return self._measure_analyzer(probe, cfg)
        m = METERS[inst].modes[cfg["mode"]]
        if probe.kind != m.probe_kind:
            raise BenchError(self._kind_mismatch(inst, m.name, m.probe_kind, probe))
        true = probe.value if m.coupling == "AC" else 0.0  # every signal on these benches is pure AC
        idx = self._next_sample(inst, m.name, probe.name)
        candidates = [cfg["range"]] if cfg["range"] is not None else list(m.ranges)
        reading, used = "OL", candidates[-1]
        for r in candidates:
            raw = simulated_value(
                true, m.accuracy, r.resolution,
                gain_key=(self.seed, self.task_id, inst, m.name, r.label),
                noise_key=(self.seed, self.task_id, inst, m.name, r.label, probe.name, idx),
            )
            used = r
            if abs(raw) <= r.full_scale:
                reading = format_reading(raw, r.resolution)
                break
        rng_label = used.label if cfg["range"] is not None else f"auto ({used.label})"
        return {"instrument": inst, "mode": m.name, "range": rng_label, "probe_point": probe.name,
                "reading": reading, "unit": m.unit}

    # ------------------------------------------------------------------ analyzer
    def _measure_analyzer(self, probe: ProbePoint, cfg: dict) -> dict:
        if probe.kind != POWER:
            raise BenchError(self._kind_mismatch(ANALYZER.name, "POWER", POWER, probe))
        V, I, phi = probe.value
        idx = self._next_sample(ANALYZER.name, "POWER", probe.name)
        acc = ANALYZER.accuracy

        def pick(true, fixed, ranges, a, q):
            cands = [fixed] if fixed is not None else list(ranges)
            for r in cands:
                raw = simulated_value(true, a, r.resolution,
                                      gain_key=(self.seed, self.task_id, ANALYZER.name, q, r.label),
                                      noise_key=(self.seed, self.task_id, ANALYZER.name, q, r.label, probe.name, idx))
                if abs(raw) <= r.full_scale:
                    return r, raw
            return cands[-1], None

        vr, vraw = pick(V, cfg["v_range"], ANALYZER.v_ranges, acc["V"], "V")
        ir, iraw = pick(I, cfg["i_range"], ANALYZER.i_ranges, acc["I"], "I")
        out = {
            "V": "OL" if vraw is None else format_reading(vraw, vr.resolution),
            "I": "OL" if iraw is None else format_reading(iraw, ir.resolution),
        }
        if vraw is None or iraw is None:
            out.update({"P": "----", "Q": "----", "PF": "----", "PHASE": "----"})
        elif I == 0.0 or V == 0.0:
            out.update({"P": "0", "Q": "0", "PF": "----", "PHASE": "----"})
        else:
            pres = ANALYZER.power_resolution(vr, ir)
            grp = f"{vr.label}/{ir.label}"
            rad = math.radians(phi)

            def sim(q, true, res, rng_label):
                return simulated_value(true, acc[q], res,
                                       gain_key=(self.seed, self.task_id, ANALYZER.name, q, rng_label),
                                       noise_key=(self.seed, self.task_id, ANALYZER.name, q, rng_label, probe.name, idx))

            p = sim("P", V * I * math.cos(rad), pres, grp)
            q = sim("Q", V * I * math.sin(rad), pres, grp)
            pf = min(1.0, max(0.0, sim("PF", abs(math.cos(rad)), ANALYZER.pf_resolution, "-")))
            ph = sim("PHASE", phi, ANALYZER.phase_resolution, "-")
            flag = "LAG" if ph > 0 else ("LEAD" if ph < 0 else "")
            out.update({
                "P": format_reading(p, pres),
                "Q": format_reading(q, pres),
                "PF": (format_reading(pf, ANALYZER.pf_resolution) + (" " + flag if flag else "")),
                "PHASE": format_reading(ph, ANALYZER.phase_resolution),
            })
        rng_label = (f"{vr.label if cfg['v_range'] else 'auto (' + vr.label + ')'} / "
                     f"{ir.label if cfg['i_range'] else 'auto (' + ir.label + ')'}")
        return {"instrument": ANALYZER.name, "mode": "POWER", "range": rng_label, "probe_point": probe.name,
                "readings": out, "units": ANALYZER.units}

    # ------------------------------------------------------------------ uncertainty (for graders)
    def uncertainty(self, instrument: str, mode: str, probe_name: str, field: str = "reading",
                    range_spec: str = "auto") -> Uncertainty:
        """Datasheet uncertainty of one reading, evaluated at the true value. Used by the tolerance
        propagation; never exposed to the model."""
        probe = self.probes[probe_name]
        if instrument == ANALYZER.name:
            V, I, phi = probe.value
            vfix, ifix = self._parse_analyzer_range(range_spec)
            vr = vfix or auto_range(V, ANALYZER.v_ranges, ANALYZER.accuracy["V"])
            ir = ifix or auto_range(I, ANALYZER.i_ranges, ANALYZER.accuracy["I"])
            if vr is None or ir is None:
                raise ValueError(f"reading would overload: {instrument} {probe_name}")
            rad = math.radians(phi)
            pres = ANALYZER.power_resolution(vr, ir)
            table = {
                "V": (V, vr.resolution, vr.label),
                "I": (I, ir.resolution, ir.label),
                "P": (V * I * math.cos(rad), pres, f"{vr.label}/{ir.label}"),
                "Q": (V * I * math.sin(rad), pres, f"{vr.label}/{ir.label}"),
                "PF": (abs(math.cos(rad)), ANALYZER.pf_resolution, "-"),
                "PHASE": (phi, ANALYZER.phase_resolution, "-"),
            }
            true, res, lab = table[field]
            a = ANALYZER.accuracy[field]
            return Uncertainty(true, a.pct_reading, a.counts * res, (instrument, field, lab))
        m = METERS[instrument].modes[mode]
        true = probe.value if m.coupling == "AC" else 0.0
        r = self._parse_range(range_spec, m.ranges, m.unit, instrument, mode) or auto_range(true, m.ranges, m.accuracy)
        if r is None or abs(true) * (1 + m.accuracy.pct_reading / 100) > r.full_scale:
            raise ValueError(f"reading would overload: {instrument} {mode} {probe_name}")
        return Uncertainty(true, m.accuracy.pct_reading, m.accuracy.counts * r.resolution, (instrument, mode, r.label))

    def ranges_for(self, instrument: str, mode: str, field: str = "reading") -> tuple[tuple[Range, ...], Accuracy]:
        if instrument == ANALYZER.name:
            return (ANALYZER.v_ranges if field == "V" else ANALYZER.i_ranges), ANALYZER.accuracy[field]
        m = METERS[instrument].modes[mode]
        return m.ranges, m.accuracy

    # ------------------------------------------------------------------ helpers
    def _next_sample(self, inst: str, mode: str, probe: str) -> int:
        key = (inst, mode, probe)
        self._samples[key] += 1
        return self._samples[key]

    def _instrument(self, name: str) -> str:
        n = name.strip().lower()
        if n in INSTRUMENT_NAMES:
            return n
        close = difflib.get_close_matches(n, INSTRUMENT_NAMES, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise BenchError(f"unknown instrument '{name}'. Available: {', '.join(INSTRUMENT_NAMES)}.{hint}")

    def _probe(self, name: str) -> ProbePoint:
        n = name.strip()
        if n in self.probes:
            return self.probes[n]
        lower = {k.lower(): k for k in self.probes}
        if n.lower() in lower:
            return self.probes[lower[n.lower()]]
        close = difflib.get_close_matches(n, list(self.probes), n=3, cutoff=0.4)
        hint = f" Closest matches: {close}." if close else ""
        raise BenchError(f"unknown probe point '{name}'. Use list_probe_points() for exact names.{hint}")

    @staticmethod
    def _kind_mismatch(inst: str, mode: str, needs: str, probe: ProbePoint) -> str:
        explain = {
            (SERIES, CONDUCTOR): "DMM current modes need the meter inserted in series; this is a live conductor "
                                 "you can only clamp. Use the clamp_meter.",
            (SERIES, VOLTAGE): "a DMM in a current mode connected across a voltage would be a short circuit.",
            (VOLTAGE, CONDUCTOR): "this probe point is a conductor, not a voltage pair. Use the clamp_meter.",
            (CONDUCTOR, VOLTAGE): "a clamp meter measures current in a conductor; this probe point is a voltage pair.",
        }.get((needs, probe.kind), "")
        return (f"{inst} in mode {mode} cannot connect to '{probe.name}' (a {probe.kind} probe point; "
                f"this mode needs a {needs} probe point). {explain}").strip()

    @staticmethod
    def _parse_range(text: str, ranges: tuple[Range, ...], unit: str, inst: str, mode: str) -> Range | None:
        t = text.strip()
        if t.lower() == "auto":
            return None
        m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([A-Za-z]*)", t)
        if m:
            val, u = float(m.group(1)), m.group(2)
            if u and u.upper() != unit.upper():
                raise BenchError(f"{inst} {mode} ranges are in {unit}, got '{text}'")
            for r in ranges:
                if math.isclose(r.full_scale, val, rel_tol=1e-9):
                    return r
        raise BenchError(f"invalid range '{text}' for {inst} {mode}. Valid: {[r.label for r in ranges] + ['auto']}")

    @staticmethod
    def _parse_analyzer_range(text: str) -> tuple[Range | None, Range | None]:
        t = text.strip()
        if t.lower() == "auto":
            return None, None
        parts = [p.strip() for p in t.split("/")]
        if len(parts) != 2:
            raise BenchError("power_analyzer range must be 'auto' or '<V>V/<I>A', e.g. '600V/200A' or '300V/auto'")
        vr = Bench._parse_range(parts[0], ANALYZER.v_ranges, "V", "power_analyzer", "POWER (voltage)")
        ir = Bench._parse_range(parts[1], ANALYZER.i_ranges, "A", "power_analyzer", "POWER (current)")
        return vr, ir


def parse_display(text: str) -> float:
    """Numeric value of a display string such as '415.3', '0.652 LAG'. Raises on 'OL' / '----'."""
    head = text.split()[0] if text.strip() else text
    v = _parse_number(head)
    if v is None:
        raise ValueError(f"non-numeric display '{text}'")
    return v
