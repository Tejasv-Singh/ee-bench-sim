"""Instrument specification primitives: ranges, accuracy specs, seeded noise, display formatting.

Error model (documented in README):
  A datasheet spec of ±(p% of reading + n counts) is realised as two parts:
    * a systematic gain error g, drawn once per (seed, instrument, quantity, range) from
      N(0, (p/3)%) clipped to ±p%. It is the same every time you use that range, exactly like
      a real meter's calibration error, so ratios taken on one range cancel most of it.
    * a random error of up to (n - 0.5) counts, drawn per measurement from a clipped normal,
      followed by quantisation to the display resolution (another ±0.5 count).
  The total error therefore never exceeds the datasheet spec.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Range:
    full_scale: float
    resolution: float
    unit: str

    @property
    def label(self) -> str:
        return f"{self.full_scale:g} {self.unit}"


@dataclass(frozen=True)
class Accuracy:
    pct_reading: float  # percent of reading
    counts: int  # counts of the least significant digit

    def bound(self, value: float, resolution: float) -> float:
        return abs(value) * self.pct_reading / 100.0 + self.counts * resolution

    def describe(self) -> str:
        if self.pct_reading == 0:
            return f"±{self.counts} counts"
        return f"±({self.pct_reading:g}% of reading + {self.counts} counts)"


def rng_for(*key) -> np.random.Generator:
    """Deterministic generator from an arbitrary hashable key (stable across runs/platforms)."""
    digest = hashlib.sha256(repr(key).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def clipped_normal(rng: np.random.Generator, limit: float) -> float:
    """Normal with sigma = limit/3, clipped to ±limit (so it always stays inside the spec)."""
    if limit <= 0:
        return 0.0
    return float(np.clip(rng.normal(0.0, limit / 3.0), -limit, limit))


def decimals_for(resolution: float) -> int:
    return max(0, -math.floor(math.log10(resolution) + 1e-9))


def format_reading(value: float, resolution: float) -> str:
    d = decimals_for(resolution)
    q = round(value / resolution) * resolution
    s = f"{q:.{d}f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s


def simulated_value(true_value: float, acc: Accuracy, resolution: float, gain_key: tuple, noise_key: tuple) -> float:
    """Raw (unquantised) instrument value for a true value. See module docstring."""
    gain = clipped_normal(rng_for("gain", *gain_key), acc.pct_reading / 100.0)
    noise = clipped_normal(rng_for("noise", *noise_key), max(acc.counts - 0.5, 0.0))
    return true_value * (1.0 + gain) + noise * resolution


def auto_range(true_value: float, ranges: tuple[Range, ...], acc: Accuracy) -> Range | None:
    """Range an autoranging meter is guaranteed to settle on for any error inside the spec.

    Uses the upper edge of the error band, so it is the conservative (coarser) choice.
    Returns None if even the top range would overload.
    """
    for r in ranges:
        if abs(true_value) * (1 + acc.pct_reading / 100.0) + acc.counts * r.resolution <= r.full_scale:
            return r
    return None


def auto_range_is_stable(true_value: float, ranges: tuple[Range, ...], acc: Accuracy) -> bool:
    """True if every in-spec reading of this value autoranges to the same range."""
    hi = auto_range(true_value, ranges, acc)
    if hi is None:
        return False
    for r in ranges:
        lo_edge = abs(true_value) * (1 - acc.pct_reading / 100.0) - acc.counts * r.resolution
        if lo_edge <= r.full_scale:
            return r == hi
    return False
