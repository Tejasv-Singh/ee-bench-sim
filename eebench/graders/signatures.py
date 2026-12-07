"""Error-signature tagging.

Each variant carries a list of trap candidates per quantity: the exact value a specific, named
engineering mistake would produce for THIS hidden circuit (e.g. truth x sqrt(3), the impedance
referred with a instead of a^2, the load PF read straight off a line-to-line wattmeter channel).
A wrong answer is tagged with the first candidate whose matching window contains it. Windows are
the truth's tolerance band scaled to the candidate, and variant generation guarantees that windows
of different tags do not overlap each other or the truth band, so a tag is never ambiguous.

Tags (see README for the full list and what each means):
  sqrt3_line_phase, per_phase_vs_total, impedance_referral, per_unit_base, pf_sign_convention,
  line_angle_30deg, ratio_inverted, voltage_drop_magnitude, thevenin_angle_ignored,
  prefault_nominal_voltage, unit_prefix, wrong_dimension, untagged
"""

from __future__ import annotations

TAGS = (
    "sqrt3_line_phase", "per_phase_vs_total", "impedance_referral", "per_unit_base", "pf_sign_convention",
    "line_angle_30deg", "ratio_inverted", "voltage_drop_magnitude", "thevenin_angle_ignored",
    "prefault_nominal_voltage", "unit_prefix", "wrong_dimension", "untagged",
)


def match_signature(variant, key: str, value: float) -> tuple[str, str]:
    for trap in variant.traps.get(key, []):
        if abs(value - trap.value) <= variant.trap_window(key, trap.value):
            return trap.tag, trap.note
    return "untagged", ""
