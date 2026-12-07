"""Task 1 - Three-phase power (the sqrt(3) trap).

Hidden circuit: a stiff, balanced, positive-sequence 3-wire supply feeding a balanced load that is
either wye- or delta-connected, with impedance angle theta (lagging or leading).

What the bench exposes: line-to-line voltages, line currents (clamp only), and - depending on the
connection - the wye star point or one delta branch current. The power analyzer is wired as in the
standard two-wattmeter (Blondel) connection for a 3-wire system: ch1 = (V_AB, I_A), ch2 = (V_CB, I_C).
Each channel's displayed PF/PHASE is therefore that of a line-to-line voltage against a line current:
theta + 30 deg on ch1 and theta - 30 deg on ch2, NOT the load's power factor.

Correct physics: P = W1 + W2 = sqrt(3) V_L I_L cos(theta); tan(theta) = sqrt(3)(W2 - W1)/(W1 + W2).
"""

from __future__ import annotations

import math

from ..instruments.bench import ProbePoint
from ..instruments.devices import CONDUCTOR, POWER, VOLTAGE
from .base import (SQRT3, Method, QuantitySpec, ReadingSpec, Task, Trap, Variant, abc, answer_format_block,
                   generic_traps, lag_deg, polar)

P_VAB, P_VBC, P_VCA = "line A-B voltage", "line B-C voltage", "line C-A voltage"
P_IA, P_IB, P_IC = "line A current", "line B current", "line C current"
P_VAN = "load phase A voltage (line A to load star point)"
P_IAB = "delta branch A-B current (inside load terminal box)"
P_CH1 = "power analyzer ch1 (V: A-B, I: line A)"
P_CH2 = "power analyzer ch2 (V: C-B, I: line C)"

Q_P = QuantitySpec("total_real_power", "total three-phase real power drawn by the load", "kW", "kW",
                   forbidden_unit_patterns=(r"(?i)va", r"(?i)var"))
Q_PF = QuantitySpec("power_factor", "the load's power factor (magnitude)", "", "dimensionless",
                    kind="absolute", direction=True)


def _two_wattmeter(x):
    w1, w2 = x["W1"], x["W2"]
    theta = math.atan2(SQRT3 * (w2 - w1), w1 + w2)
    return {"total_real_power": (w1 + w2) / 1000.0, "power_factor": math.cos(theta)}


def _two_wattmeter_dir(x):
    return {"power_factor": "lagging" if x["W2"] > x["W1"] else "leading"}


def _from_ch1_phase(x):
    theta = math.radians(x["PHI1"] - 30.0)
    return {"total_real_power": SQRT3 * x["VL"] * x["IL"] * math.cos(theta) / 1000.0,
            "power_factor": math.cos(theta)}


def _from_ch1_phase_dir(x):
    return {"power_factor": "lagging" if x["PHI1"] - 30.0 > 0 else "leading"}


METHODS = [
    Method("two_wattmeter", [
        ReadingSpec("W1", "power_analyzer", "POWER", P_CH1, "P"),
        ReadingSpec("W2", "power_analyzer", "POWER", P_CH2, "P"),
    ], _two_wattmeter, _two_wattmeter_dir, "P = W1 + W2; tan(theta) = sqrt3 (W2 - W1)/(W1 + W2)"),
    Method("dmm_clamp_and_ch1_phase", [
        ReadingSpec("VL", "dmm", "VAC", P_VAB),
        ReadingSpec("IL", "clamp_meter", "IAC", P_IA),
        ReadingSpec("PHI1", "power_analyzer", "POWER", P_CH1, "PHASE"),
    ], _from_ch1_phase, _from_ch1_phase_dir, "theta = PHASE(ch1) - 30; P = sqrt3 V_L I_L cos(theta)"),
    Method("analyzer_ch1_only", [
        ReadingSpec("VL", "power_analyzer", "POWER", P_CH1, "V"),
        ReadingSpec("IL", "power_analyzer", "POWER", P_CH1, "I"),
        ReadingSpec("PHI1", "power_analyzer", "POWER", P_CH1, "PHASE"),
    ], _from_ch1_phase, _from_ch1_phase_dir, "same as above with the analyzer's own V and I"),
]


class ThreePhasePowerTask(Task):
    task_id = "t1_three_phase_power"
    title = "Three-phase power (the sqrt(3) trap)"

    def sample_params(self, rng, seed):
        v_nom = float(rng.choice([208.0, 400.0, 415.0, 480.0, 600.0]))
        # Connection and PF direction follow the seed so that seeds 0-4 cover all four combinations
        # (wye/delta x lagging/leading): delta when seed % 4 in (1, 2), leading when seed is odd.
        # The unused rng.random() draws keep the original draw sequence, so seed 0 is unchanged.
        rng.random()
        v_ll = v_nom * float(rng.uniform(0.97, 1.03))
        theta = float(rng.uniform(20.0, 45.0))
        rng.random()
        return {
            "connection": "delta" if seed % 4 in (1, 2) else "wye",
            "V_nominal": v_nom,
            "V_LL": v_ll,
            "theta_deg": theta * (-1.0 if seed % 2 == 1 else 1.0),
            "S_VA": float(rng.uniform(15e3, 250e3)),
            "frequency_Hz": 60.0 if v_nom in (208.0, 480.0, 600.0) else 50.0,
        }

    def build(self, p, seed):
        vll, th, s = p["V_LL"], p["theta_deg"], p["S_VA"]
        va, vb, vc = abc(polar(vll / SQRT3, 0.0))
        zy = polar(3 * (vll / SQRT3) ** 2 / s, th)  # equivalent wye impedance per phase
        if p["connection"] == "wye":
            ia, ib, ic = va / zy, vb / zy, vc / zy
            extra = ProbePoint(P_VAN, VOLTAGE, "Phase A of the load: line A terminal to the load's star point "
                               "(the star point is brought out to the terminal block, not grounded).", abs(va))
            z_phase = zy
        else:
            zd = 3 * zy
            iab, ibc, ica = (va - vb) / zd, (vb - vc) / zd, (vc - va) / zd
            ia, ib, ic = iab - ica, ibc - iab, ica - ibc
            extra = ProbePoint(P_IAB, CONDUCTOR, "The conductor of the delta winding between terminals A and B, "
                               "accessible inside the load's terminal box.", abs(iab))
            z_phase = zd
        p_total = (va * ia.conjugate() + vb * ib.conjugate() + vc * ic.conjugate()).real
        il = abs(ia)
        if il > 900.0:
            v = Variant(self.task_id, seed, "", [], [], {}, {}, [], {}, dict(p), valid=False, invalid_reason="I>900A")
            return v

        vab, vbc, vca, vcb = va - vb, vb - vc, vc - va, vc - vb
        probes = [
            ProbePoint(P_VAB, VOLTAGE, "Supply line A to line B at the load terminals.", abs(vab)),
            ProbePoint(P_VBC, VOLTAGE, "Supply line B to line C at the load terminals.", abs(vbc)),
            ProbePoint(P_VCA, VOLTAGE, "Supply line C to line A at the load terminals.", abs(vca)),
            ProbePoint(P_IA, CONDUCTOR, "Line A conductor feeding the load.", abs(ia)),
            ProbePoint(P_IB, CONDUCTOR, "Line B conductor feeding the load.", abs(ib)),
            ProbePoint(P_IC, CONDUCTOR, "Line C conductor feeding the load.", abs(ic)),
            extra,
            ProbePoint(P_CH1, POWER, "Analyzer channel 1: voltage leads on lines A and B (A = +), current clamp "
                       "on line A (arrow toward the load).", (abs(vab), abs(ia), lag_deg(vab, ia))),
            ProbePoint(P_CH2, POWER, "Analyzer channel 2: voltage leads on lines C and B (C = +), current clamp "
                       "on line C (arrow toward the load).", (abs(vcb), abs(ic), lag_deg(vcb, ic))),
        ]
        pf = math.cos(math.radians(th))
        truth = {"total_real_power": p_total / 1000.0, "power_factor": pf}
        direction = {"power_factor": "lagging" if th > 0 else "leading"}
        t_kw = truth["total_real_power"]
        s_kva = SQRT3 * abs(vab) * il / 1000.0
        traps = {
            "total_real_power": [
                Trap("line_angle_30deg", s_kva * math.cos(math.radians(th + 30)),
                     "used ch1 (line-to-line V vs line I) power factor as the load PF"),
                Trap("line_angle_30deg", s_kva * math.cos(math.radians(th - 30)),
                     "used ch2 (line-to-line V vs line I) power factor as the load PF"),
            ] + generic_traps(t_kw),
            "power_factor": [
                Trap("line_angle_30deg", abs(math.cos(math.radians(th + 30))), "read ch1 PF directly"),
                Trap("line_angle_30deg", abs(math.cos(math.radians(th - 30))), "read ch2 PF directly"),
                Trap("sqrt3_line_phase", pf / SQRT3, "PF = P / (3 V_L I_L)"),
                Trap("sqrt3_line_phase", pf * SQRT3, "PF = P / (V_L I_L)"),
            ],
        }
        prompt = (
            f"A balanced three-phase load is connected to a stiff 3-wire supply (no neutral conductor), "
            f"{p['frequency_Hz']:g} Hz, phase sequence A-B-C. The load's nameplate reads: "
            f"\"{p['connection']}-connected, {p['V_nominal']:g} V\". The supply voltage may differ from nominal, "
            f"so measure what you need.\n\n"
            f"Determine the total real power drawn by the load and its power factor, stating whether the power "
            f"factor is lagging or leading.\n\n" + answer_format_block([Q_P, Q_PF])
        )
        hidden = dict(p, Z_phase_ohm=[z_phase.real, z_phase.imag], I_line_A=il, P_total_W=p_total)
        return Variant(self.task_id, seed, prompt, probes, [Q_P, Q_PF], truth, direction, METHODS, traps, hidden)
