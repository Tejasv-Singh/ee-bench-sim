"""Task 3 - Three-phase bolted fault current, from a Thevenin estimate made by measurement.

Hidden circuit: a balanced source with per-phase EMF E behind Z_th = R + jX (X/R between 0.8 and 2.5),
feeding an LV 3-phase 4-wire bus. Two calibrated test loads can be switched on, one at a time:
a resistive bank R_L per phase and a reactor bank jX_L per phase (both wye).

Measured: |V| at no load (= E), |V_R| with the resistor bank, |V_X| with the reactor bank. Then
  (R + R_L)^2 + X^2 = (E R_L / V_R)^2      and      R^2 + (X + X_L)^2 = (E X_L / V_X)^2,
two equations in R and X (solved in closed form below). Fault current I_f = E / |Z_th|.

One magnitude drop with a single load cannot give |Z_th| unless you know its angle, which is
exactly the 'treat it as purely resistive / purely reactive' trap.
"""

from __future__ import annotations

import math

from ..instruments.bench import ProbePoint
from ..instruments.devices import CONDUCTOR, POWER, VOLTAGE
from .base import SQRT3, Method, QuantitySpec, ReadingSpec, Task, Trap, Variant, answer_format_block, generic_traps, lag_deg, polar

COND = {"0": "no test load", "R": "resistive bank connected", "X": "reactor bank connected"}


def p_vln(c):
    return f"bus A-N voltage, {COND[c]}"


def p_vll(c):
    return f"bus A-B voltage, {COND[c]}"


def p_i(c):
    return f"test-load line A current, {COND[c]}"


def p_pa(c):
    return f"power analyzer at bus (V: A-N, I: line A), {COND[c]}"


Q_IF = QuantitySpec("fault_current", "symmetrical three-phase bolted fault current at the bus (RMS)", "kA", "kA")


def solve_thevenin(e: float, v_r: float, v_x: float, r_l: float, x_l: float) -> tuple[float, float]:
    """Return (R, X) of the source impedance from the two loaded-voltage magnitudes."""
    a1 = (e * r_l / v_r) ** 2 - r_l ** 2
    b1 = (e * x_l / v_x) ** 2 - x_l ** 2
    p, q = 1 / (4 * r_l ** 2), 1 / (4 * x_l ** 2)
    # s = |Z|^2 satisfies (p+q) s^2 - (2 p a1 + 2 q b1 + 1) s + (p a1^2 + q b1^2) = 0
    A, B, C = p + q, -(2 * p * a1 + 2 * q * b1 + 1), p * a1 ** 2 + q * b1 ** 2
    disc = max(B * B - 4 * A * C, 0.0)
    best = None
    for s in ((-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)):
        if s <= 0:
            continue
        r, x = (a1 - s) / (2 * r_l), (b1 - s) / (2 * x_l)
        if r >= -1e-12 and x >= -1e-12 and (best is None or s < best[0]):
            best = (s, r, x)
    if best is None:
        return float("nan"), float("nan")
    return best[1], best[2]


class FaultCurrentTask(Task):
    task_id = "t3_fault_current"
    title = "Three-phase bolted fault current via Thevenin measurement"

    def sample_params(self, rng, seed):
        v_nom = float(rng.choice([208.0, 240.0, 400.0, 415.0, 480.0]))
        hi = rng.random() < 0.6
        return {
            "V_nominal": v_nom,
            "V_oc_frac": float(rng.uniform(1.03, 1.09) if hi else rng.uniform(0.92, 0.97)),
            "I_fault_A": float(rng.uniform(800.0, 5000.0)),
            "XR": float(rng.uniform(0.8, 2.5)),
            "kR": float(rng.uniform(2.5, 7.0)),
            "kX": float(rng.uniform(2.5, 7.0)),
            "frequency_Hz": 60.0 if v_nom in (208.0, 240.0, 480.0) else 50.0,
        }

    def build(self, p, seed):
        e = p["V_nominal"] * p["V_oc_frac"] / SQRT3
        zmag = e / p["I_fault_A"]
        z = polar(zmag, math.degrees(math.atan(p["XR"])))
        r_l = round(p["kR"] * zmag, 4)  # calibrated bank values are given to 4 decimals
        x_l = round(p["kX"] * zmag, 4)
        e_ph = complex(e, 0.0)
        i_r = e_ph / (z + r_l)
        i_x = e_ph / (z + 1j * x_l)
        v_r = i_r * r_l
        v_x = i_x * 1j * x_l
        hidden = dict(p, Z_th_ohm=[z.real, z.imag], R_L=r_l, X_L=x_l, E_LN=e, I_R=abs(i_r), I_X=abs(i_x))
        if max(abs(i_r), abs(i_x)) > 900:
            return Variant(self.task_id, seed, "", [], [], {}, {}, [], {}, hidden, valid=False,
                           invalid_reason="test-load current > 900 A")
        vols = {"0": e_ph, "R": v_r, "X": v_x}
        curs = {"0": 0j, "R": i_r, "X": i_x}
        probes = []
        for c in ("0", "R", "X"):
            probes.append(ProbePoint(p_vln(c), VOLTAGE, f"Bus phase A to neutral, {COND[c]}.", abs(vols[c])))
            probes.append(ProbePoint(p_vll(c), VOLTAGE, f"Bus line A to line B, {COND[c]}.", SQRT3 * abs(vols[c])))
        for c in ("R", "X"):
            probes.append(ProbePoint(p_i(c), CONDUCTOR, f"Line A conductor feeding the test load, {COND[c]}.",
                                     abs(curs[c])))
        for c in ("0", "R", "X"):
            phi = lag_deg(vols[c], curs[c]) if c != "0" else 0.0
            probes.append(ProbePoint(p_pa(c), POWER, f"Analyzer at the bus: V leads A to N, clamp on line A toward "
                                     f"the test load; {COND[c]}.", (abs(vols[c]), abs(curs[c]), phi)))
        i_f = e / zmag
        truth = {"fault_current": i_f / 1000.0}

        def from_ln(x):
            r, xx = solve_thevenin(x["V0"], x["VR"], x["VX"], r_l, x_l)
            return {"fault_current": x["V0"] / math.hypot(r, xx) / 1000.0}

        def from_ll(x):
            r, xx = solve_thevenin(x["V0"], x["VR"], x["VX"], r_l, x_l)
            return {"fault_current": x["V0"] / SQRT3 / math.hypot(r, xx) / 1000.0}

        methods = [
            Method("analyzer_LN_two_loads", [ReadingSpec(k, "power_analyzer", "POWER", p_pa(c), "V")
                                             for k, c in (("V0", "0"), ("VR", "R"), ("VX", "X"))], from_ln,
                   description="E, V_R, V_X on one range; solve for R, X; I_f = E/|Z|"),
            Method("dmm_LN_two_loads", [ReadingSpec(k, "dmm", "VAC", p_vln(c))
                                        for k, c in (("V0", "0"), ("VR", "R"), ("VX", "X"))], from_ln),
            Method("dmm_LL_two_loads", [ReadingSpec(k, "dmm", "VAC", p_vll(c))
                                        for k, c in (("V0", "0"), ("VR", "R"), ("VX", "X"))], from_ll),
        ]
        # All three readings of a method must land on one range, or gain sharing does not apply.
        # finalize() rejects unstable autoranging; here we also require the SAME range for the set.
        from ..instruments.spec import auto_range
        from ..instruments.devices import ANALYZER, DMM
        for vals, ranges, acc in (
            ([abs(vols[c]) for c in vols], ANALYZER.v_ranges, ANALYZER.accuracy["V"]),
            ([abs(vols[c]) for c in vols], DMM.modes["VAC"].ranges, DMM.modes["VAC"].accuracy),
            ([SQRT3 * abs(vols[c]) for c in vols], DMM.modes["VAC"].ranges, DMM.modes["VAC"].accuracy),
        ):
            if len({auto_range(v, ranges, acc) for v in vals}) != 1:
                return Variant(self.task_id, seed, "", [], [], {}, {}, [], {}, hidden, valid=False,
                               invalid_reason="test-load voltages straddle a range boundary")

        t = truth["fault_current"]
        v_nom_ln = p["V_nominal"] / SQRT3
        ar, ax, vr, vx = r_l, x_l, abs(v_r), abs(v_x)
        A, B = (e * ar / vr) ** 2, (e * ax / vx) ** 2
        cands = [
            Trap("thevenin_angle_ignored", e / (ar * (e / vr - 1)) / 1000,
                 "Z = R_L (E/V_R - 1): source treated as purely resistive (resistor-bank data)", True),
            Trap("thevenin_angle_ignored", e / (ax * (e / vx - 1)) / 1000,
                 "Z = X_L (E/V_X - 1): source treated as purely reactive (reactor-bank data)"),
        ]
        if B > ax ** 2:
            cands.append(Trap("thevenin_angle_ignored", e / math.sqrt(B - ax ** 2) / 1000,
                              "source treated as purely resistive, reactor-bank data"))
        if A > ar ** 2:
            cands.append(Trap("thevenin_angle_ignored", e / math.sqrt(A - ar ** 2) / 1000,
                              "source treated as purely reactive, resistor-bank data"))
        scalar_z = math.hypot((e - vr) / abs(i_r), (e - vx) / abs(i_x))
        cands.append(Trap("voltage_drop_magnitude", e / scalar_z / 1000,
                          "R and X taken from scalar voltage drops (E - |V|)/I instead of phasor drops", True))
        cands.append(Trap("prefault_nominal_voltage", t * v_nom_ln / e,
                          "used the nominal voltage instead of the measured pre-fault (open-circuit) voltage"))
        traps = {"fault_current": cands + generic_traps(t)}
        prompt = (
            f"An LV three-phase 4-wire bus, nominal {p['V_nominal']:g} V line-to-line, {p['frequency_Hz']:g} Hz, "
            f"phase sequence A-B-C, is fed from a source of unknown impedance. Treat the source as a balanced "
            f"Thevenin equivalent: a fixed EMF behind a series impedance per phase, unchanged by load.\n"
            f"Two calibrated test loads can be switched onto the bus, one at a time:\n"
            f"  - resistive load bank, wye-connected, {r_l:.4f} ohm per phase (reactance negligible)\n"
            f"  - reactor bank, wye-connected, {x_l:.4f} ohm reactance per phase at {p['frequency_Hz']:g} Hz "
            f"(resistance negligible)\n"
            f"The probe points name the test-load condition they are measured under.\n\n"
            f"Find the symmetrical three-phase bolted fault current at the bus.\n\n" + answer_format_block([Q_IF])
        )
        return Variant(self.task_id, seed, prompt, probes, [Q_IF], truth, {}, methods, traps, hidden)
