"""The three bench instruments and their datasheet specs.

The specs are typical of real handheld/benchtop instruments (they are not copied from any one
datasheet). They are reported verbatim to the model by list_instruments().
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .spec import Accuracy, Range

# Probe-point kinds
VOLTAGE = "voltage"  # two terminals; voltmeters connect across them
CONDUCTOR = "conductor"  # a live conductor; only clamp-type current sensors can read it
SERIES = "series"  # a break in the circuit where a DMM can be inserted (none exposed in these tasks)
POWER = "power"  # a pre-wired power-analyzer channel (voltage pair + current clamp)


def _ranges(unit: str, pairs) -> tuple[Range, ...]:
    return tuple(Range(float(fs), float(res), unit) for fs, res in pairs)


@dataclass(frozen=True)
class ModeSpec:
    name: str
    description: str
    unit: str
    ranges: tuple[Range, ...]
    accuracy: Accuracy
    probe_kind: str
    coupling: str  # "AC" or "DC"


@dataclass(frozen=True)
class MeterSpec:
    name: str
    model: str
    description: str
    modes: dict

    def describe(self) -> dict:
        return {
            "name": self.name,
            "type": self.model,
            "notes": self.description,
            "modes": {
                m.name: {
                    "measures": m.description,
                    "unit": m.unit,
                    "ranges": [r.label for r in m.ranges] + ["auto"],
                    "resolution_per_range": {r.label: f"{r.resolution:g} {r.unit}" for r in m.ranges},
                    "accuracy": m.accuracy.describe(),
                    "connects_to": m.probe_kind + " probe points",
                }
                for m in self.modes.values()
            },
        }


DMM = MeterSpec(
    name="dmm",
    model="6000-count true-RMS handheld digital multimeter",
    description=(
        "Reads 'OL' when the input exceeds the selected range. Current modes require the meter to be "
        "inserted in series with the circuit, so they only work on 'series' probe points."
    ),
    modes={
        "VAC": ModeSpec("VAC", "AC voltage (true RMS)", "V",
                        _ranges("V", [(6, 0.001), (60, 0.01), (600, 0.1), (1000, 1)]), Accuracy(0.8, 3), VOLTAGE, "AC"),
        "VDC": ModeSpec("VDC", "DC voltage", "V",
                        _ranges("V", [(6, 0.001), (60, 0.01), (600, 0.1), (1000, 1)]), Accuracy(0.5, 2), VOLTAGE, "DC"),
        "IAC": ModeSpec("IAC", "AC current (true RMS), meter in series", "A",
                        _ranges("A", [(0.6, 0.0001), (6, 0.001), (10, 0.01)]), Accuracy(1.5, 3), SERIES, "AC"),
        "IDC": ModeSpec("IDC", "DC current, meter in series", "A",
                        _ranges("A", [(0.6, 0.0001), (6, 0.001), (10, 0.01)]), Accuracy(1.0, 3), SERIES, "DC"),
    },
)

CLAMP = MeterSpec(
    name="clamp_meter",
    model="AC/DC clamp meter, 6000 counts",
    description="Clamps around a single conductor. Reads 'OL' when the current exceeds the selected range.",
    modes={
        "IAC": ModeSpec("IAC", "AC current (true RMS) in the clamped conductor", "A",
                        _ranges("A", [(60, 0.01), (600, 0.1), (1000, 1)]), Accuracy(2.0, 5), CONDUCTOR, "AC"),
        "IDC": ModeSpec("IDC", "DC current in the clamped conductor", "A",
                        _ranges("A", [(60, 0.01), (600, 0.1), (1000, 1)]), Accuracy(2.5, 5), CONDUCTOR, "DC"),
    },
)


class AnalyzerSpec:
    """Single-channel-at-a-time power analyzer. Each 'power' probe point is a channel pre-wired
    to one voltage pair and one current clamp. One measurement returns every quantity."""

    name = "power_analyzer"
    model = "Benchtop power analyzer with clamp-on current sensors"
    mode = "POWER"
    v_ranges = _ranges("V", [(150, 0.01), (300, 0.01), (600, 0.01), (1000, 0.1)])
    i_ranges = _ranges("A", [(5, 0.0001), (50, 0.001), (200, 0.01), (1000, 0.1)])
    accuracy = {
        "V": Accuracy(0.1, 5),
        "I": Accuracy(0.3, 5),
        "P": Accuracy(0.4, 5),
        "Q": Accuracy(0.6, 5),
        "PF": Accuracy(0.0, 3),
        "PHASE": Accuracy(0.0, 10),
    }
    pf_resolution = 0.001
    phase_resolution = 0.01
    units = {"V": "V", "I": "A", "P": "W", "Q": "var", "PF": "", "PHASE": "deg"}

    @staticmethod
    def power_resolution(vr: Range, ir: Range) -> float:
        return 10.0 ** (math.floor(math.log10(vr.full_scale * ir.full_scale)) - 5)

    @classmethod
    def describe(cls) -> dict:
        return {
            "name": cls.name,
            "type": cls.model,
            "notes": (
                "Connects only to 'power' probe points (pre-wired channels). The channel's voltage pair and "
                "current conductor are named in the probe point. A measurement returns V, I, P, Q, PF and PHASE "
                "for that channel's voltage and current. P = V*I*cos(PHASE), Q = V*I*sin(PHASE). "
                "PHASE is the angle by which the channel current lags the channel voltage (positive = current "
                "lagging), in degrees. PF is |cos(PHASE)| with a LAG/LEAD flag. "
                "If V or I exceeds its range, that quantity reads 'OL' and P, Q, PF, PHASE read '----'."
            ),
            "modes": {
                "POWER": {
                    "range_syntax": "'auto', or '<V range>V/<I range>A' e.g. '600V/200A'; either half may be 'auto'",
                    "voltage_ranges": [r.label for r in cls.v_ranges],
                    "current_ranges": [r.label for r in cls.i_ranges],
                    "resolution": {
                        "V": {r.label: f"{r.resolution:g} V" for r in cls.v_ranges},
                        "I": {r.label: f"{r.resolution:g} A" for r in cls.i_ranges},
                        "P,Q": "10^(floor(log10(Vrange*Irange)) - 5) W or var",
                        "PF": f"{cls.pf_resolution:g}",
                        "PHASE": f"{cls.phase_resolution:g} deg",
                    },
                    "accuracy": {k: a.describe() for k, a in cls.accuracy.items()},
                }
            },
        }


METERS = {DMM.name: DMM, CLAMP.name: CLAMP}
ANALYZER = AnalyzerSpec
INSTRUMENT_NAMES = (DMM.name, CLAMP.name, AnalyzerSpec.name)
