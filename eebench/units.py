"""Unit parsing for final answers (pint)."""

from __future__ import annotations

import re

import pint

ureg = pint.UnitRegistry()
ureg.define("per_unit = 1 = pu")


class UnitParseError(ValueError):
    pass


class WrongDimension(ValueError):
    pass


_DIMENSIONLESS = {"", "dimensionless", "unitless", "none", "1", "-", "n/a", "na", "pf", "ratio"}


def normalize_unit(unit: str | None) -> str:
    s = (unit or "").strip()
    low = s.lower()
    if low in _DIMENSIONLESS:
        return ""
    if low in ("p.u.", "p.u", "per unit", "per-unit", "pu", "p u"):
        return "pu"
    s = s.replace("Ω", "ohm").replace("Ω", "ohm")
    s = re.sub(r"(?i)ohms?\b", "ohm", s)
    s = s.replace("rms", "").replace("RMS", "").strip()
    return s


def convert(value, unit: str | None, target: str, forbidden: tuple[str, ...] = ()) -> float:
    """Convert value [unit] to the target unit. Raises WrongDimension or UnitParseError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            value = float(value)
        except (TypeError, ValueError) as e:
            raise UnitParseError(f"value {value!r} is not a number") from e
    u = normalize_unit(unit)
    for pat in forbidden:
        if u and re.search(pat, u):
            raise WrongDimension(f"unit '{unit}' is not a unit of the requested quantity")
    try:
        q = ureg.Quantity(float(value), u) if u else ureg.Quantity(float(value))
        tgt = ureg.Quantity(1.0, target) if target else ureg.Quantity(1.0)
    except Exception as e:  # pint raises several error types for unparseable strings
        raise UnitParseError(f"cannot parse unit '{unit}'") from e
    if q.dimensionality != tgt.dimensionality:
        raise WrongDimension(f"unit '{unit}' has dimension {q.dimensionality}, expected {tgt.dimensionality}")
    return float(q.to(tgt.units).magnitude)
