"""Task 2 - Per-unit across a transformer.

Hidden circuit (balanced 3-phase, solved on a per-phase wye-equivalent referred to the secondary):
  stiff source -> T1 (Delta primary / grounded-Wye secondary, leakage impedance Z_T) -> secondary
  feeder (Z_line) -> constant-impedance load.
Magnetizing current is neglected (ideal core), so primary line current = secondary line current / a,
with a = V_primary_LL / V_secondary_LL (the nameplate line-to-line ratio).

Two question types, alternating with the seed:
  even seed - "feeder_impedance_pu": you can reach ONLY the secondary side. Find |Z_line| per phase in
              per-unit on a system base stated on the PRIMARY side. The base voltage on the secondary
              is V_base_pri / a, which differs from the secondary nameplate voltage when the stated
              primary base is not the primary nameplate voltage.
  odd seed  - "load_current": you can reach ONLY the primary side. Find the secondary (load) line
              current in A. The Delta-Wye winding turns ratio is sqrt(3) * a, but the LINE current ratio
              is a.
"""

from __future__ import annotations

import math

from ..instruments.bench import ProbePoint
from ..instruments.devices import CONDUCTOR, POWER, VOLTAGE
from .base import (SQRT3, Method, QuantitySpec, ReadingSpec, Task, Trap, Variant, abc, answer_format_block,
                   generic_traps, lag_deg, polar)

# secondary-side probes
S_VS_LL = "T1 secondary terminals A-B voltage"
S_VS_LN = "T1 secondary terminals A-N voltage"
S_VR_LL = "load terminals A-B voltage"
S_VR_LN = "load terminals A-N voltage"
S_VDROP = "feeder phase A conductor, sending end to receiving end (voltage across the conductor)"
S_I = "feeder phase A current"
S_PA_SEND = "power analyzer at T1 secondary (V: A-N, I: phase A)"
S_PA_RECV = "power analyzer at load terminals (V: A-N, I: phase A)"
# primary-side probes
P_VAB = "T1 primary terminals A-B voltage"
P_VBC = "T1 primary terminals B-C voltage"
P_IA = "T1 primary line A current"
P_IB = "T1 primary line B current"
P_CH1 = "power analyzer ch1 at T1 primary (V: A-B, I: line A)"
P_CH2 = "power analyzer ch2 at T1 primary (V: C-B, I: line C)"

Q_Z = QuantitySpec("feeder_impedance_pu", "magnitude of the feeder's per-phase series impedance, in per-unit "
                   "on the stated system base", "", "pu")
Q_I = QuantitySpec("load_current", "RMS line current drawn by the load on the T1 secondary side", "A", "A")

NAMEPLATES_Z = [(480, 208), (600, 208), (2400, 480), (4160, 480), (4160, 208), (12470, 480), (13800, 480)]
NAMEPLATES_I = [(480, 208), (600, 208), (480, 240), (600, 480), (208, 480), (240, 600)]
KVA = [45.0, 75.0, 112.5, 150.0, 225.0, 300.0, 500.0]


def _z_method(z_base_ohm):
    def f(x):
        return {"feeder_impedance_pu": x["VD"] / x["I"] / z_base_ohm}
    return f


def _i_method(a):
    def f(x):
        return {"load_current": x["I1"] * a}
    return f


class PerUnitTransformerTask(Task):
    task_id = "t2_per_unit_transformer"
    title = "Per-unit across a transformer"

    def sample_params(self, rng, seed):
        qtype = "feeder_impedance_pu" if seed % 2 == 0 else "load_current"
        plates = NAMEPLATES_Z if qtype == "feeder_impedance_pu" else NAMEPLATES_I
        v1, v2 = plates[int(rng.integers(len(plates)))]
        f_choices = [1.0, 0.9, 0.95, 1.05, 1.1] if qtype == "feeder_impedance_pu" else [0.87, 0.9, 1.1, 1.15, 1.2]
        return {
            "question": qtype,
            "V1_rated": float(v1), "V2_rated": float(v2),
            "S_T_VA": 1000.0 * float(rng.choice(KVA)),
            "zT_pct": float(rng.uniform(3.0, 6.0)), "XR_T": float(rng.uniform(2.0, 6.0)),
            "zline_pu_on_T": float(rng.uniform(0.02, 0.08)), "XR_line": float(rng.uniform(1.5, 4.0)),
            "load_frac": float(rng.uniform(0.4, 0.95)), "load_pf": float(rng.uniform(0.88, 0.98)),
            "V_source_frac": float(rng.uniform(0.97, 1.04)),
            "S_base_VA": float(rng.choice([100e3, 500e3, 1e6, 10e6])),
            "base_factor": float(rng.choice(f_choices)),
            "frequency_Hz": 60.0,
        }

    def build(self, p, seed):
        v1, v2, st = p["V1_rated"], p["V2_rated"], p["S_T_VA"]
        a = v1 / v2
        zb_t2 = v2 ** 2 / st  # transformer-rating impedance base, secondary side
        zt = polar(p["zT_pct"] / 100 * zb_t2, math.degrees(math.atan(p["XR_T"])))
        zl = polar(p["zline_pu_on_T"] * zb_t2, math.degrees(math.atan(p["XR_line"])))
        zload = polar(v2 ** 2 / (p["load_frac"] * st), math.degrees(math.acos(p["load_pf"])))
        v_src = v1 * p["V_source_frac"]
        e = polar(v_src / a / SQRT3, 0.0)  # source EMF referred to secondary, per phase
        i = e / (zt + zl + zload)
        vs = e - i * zt
        vr = vs - i * zl
        s_base, f = p["S_base_VA"], p["base_factor"]
        vb1 = v1 * f
        vb2 = vb1 / a
        zbase2 = vb2 ** 2 / s_base
        hidden = dict(p, a=a, Z_line_ohm=[zl.real, zl.imag], Z_T_ohm_sec=[zt.real, zt.imag],
                      I_secondary_A=abs(i), V_base_secondary=vb2)
        invalid = None
        if p["question"] == "feeder_impedance_pu" and abs(i) > 900:
            invalid = "secondary current > 900 A"
        if p["question"] == "load_current" and abs(i) / a > 900:
            invalid = "primary current > 900 A"
        if invalid:
            return Variant(self.task_id, seed, "", [], [], {}, {}, [], {}, hidden, valid=False, invalid_reason=invalid)

        plate = (f"T1 nameplate: {st / 1000:g} kVA, {v1:g} V Delta primary / {v2:g}Y/{v2 / SQRT3:.0f} V "
                 f"grounded-wye secondary, impedance {p['zT_pct']:.2f}%.")
        base = (f"System study base: {s_base / 1000:g} kVA (three-phase) and {vb1:g} V line-to-line on the T1 "
                f"PRIMARY side.")
        oneline = ("Single-line diagram: stiff utility source -> T1 -> secondary feeder -> balanced three-phase load. "
                   f"{p['frequency_Hz']:g} Hz, phase sequence A-B-C.")

        if p["question"] == "feeder_impedance_pu":
            probes = [
                ProbePoint(S_VS_LL, VOLTAGE, "Line A to line B at the T1 secondary terminals.", SQRT3 * abs(vs)),
                ProbePoint(S_VS_LN, VOLTAGE, "Line A to neutral at the T1 secondary terminals.", abs(vs)),
                ProbePoint(S_VR_LL, VOLTAGE, "Line A to line B at the load terminals (far end of the feeder).",
                           SQRT3 * abs(vr)),
                ProbePoint(S_VR_LN, VOLTAGE, "Line A to neutral at the load terminals.", abs(vr)),
                ProbePoint(S_VDROP, VOLTAGE, "Long test leads from the T1-end of the phase A feeder conductor to "
                           "its load-end: the voltage across that one conductor.", abs(i * zl)),
                ProbePoint(S_I, CONDUCTOR, "Phase A feeder conductor.", abs(i)),
                ProbePoint(S_PA_SEND, POWER, "Analyzer at T1 secondary: V leads A to N, clamp on phase A toward "
                           "the load.", (abs(vs), abs(i), lag_deg(vs, i))),
                ProbePoint(S_PA_RECV, POWER, "Analyzer at the load terminals: V leads A to N, clamp on phase A "
                           "toward the load.", (abs(vr), abs(i), lag_deg(vr, i))),
            ]
            truth = {"feeder_impedance_pu": abs(zl) / zbase2}
            t = truth["feeder_impedance_pu"]
            methods = [
                Method("drop_over_current_analyzer", [
                    ReadingSpec("VD", "dmm", "VAC", S_VDROP),
                    ReadingSpec("I", "power_analyzer", "POWER", S_PA_SEND, "I")], _z_method(zbase2),
                    description="|Z| = V_drop / I; Z_pu = |Z| * S_base / (V_base_pri / a)^2"),
                Method("drop_over_current_clamp", [
                    ReadingSpec("VD", "dmm", "VAC", S_VDROP),
                    ReadingSpec("I", "clamp_meter", "IAC", S_I)], _z_method(zbase2)),
            ]
            mag_diff = (abs(vs) - abs(vr)) / abs(i) / zbase2
            traps = [
                Trap("per_unit_base", t / a ** 2, "secondary-side ohms divided by the PRIMARY base impedance", True),
                Trap("impedance_referral", t / a, "referred to the primary with a instead of a^2", True),
                Trap("impedance_referral", t / a ** 4, "referred with 1/a^2 (wrong direction)"),
                Trap("voltage_drop_magnitude", mag_diff, "|Z| from (|V_send| - |V_recv|)/I instead of the phasor drop"),
            ]
            if f != 1.0:
                traps.insert(1, Trap("per_unit_base", t * (vb2 / v2) ** 2,
                                     "used the secondary NAMEPLATE voltage as the base instead of V_base_pri / a",
                                     True))
            traps += generic_traps(t)
            q = Q_Z
            access = ("You can access ONLY the T1 secondary side (the primary is behind a locked medium-voltage "
                      "enclosure).")
            ask = "Find the magnitude of the secondary feeder's per-phase series impedance, in per-unit on the system base."
        else:
            vab1 = SQRT3 * v_src
            # primary line quantities: balanced set, phase-A EMF e*a at angle 0, current i/a
            pa_v = polar(v_src / SQRT3, 0.0)
            pa_i = (i / a) * polar(1.0, 0.0)
            va, vb, vc = abc(pa_v)
            ia, ib, ic = abc(pa_i)
            probes = [
                ProbePoint(P_VAB, VOLTAGE, "Line A to line B at the T1 primary terminals.", abs(va - vb)),
                ProbePoint(P_VBC, VOLTAGE, "Line B to line C at the T1 primary terminals.", abs(vb - vc)),
                ProbePoint(P_IA, CONDUCTOR, "Primary line A conductor.", abs(ia)),
                ProbePoint(P_IB, CONDUCTOR, "Primary line B conductor.", abs(ib)),
                ProbePoint(P_CH1, POWER, "Analyzer ch1 at T1 primary: V leads A(+) and B, clamp on line A toward T1.",
                           (abs(va - vb), abs(ia), lag_deg(va - vb, ia))),
                ProbePoint(P_CH2, POWER, "Analyzer ch2 at T1 primary: V leads C(+) and B, clamp on line C toward T1.",
                           (abs(vc - vb), abs(ic), lag_deg(vc - vb, ic))),
            ]
            assert math.isclose(abs(va - vb), v_src, rel_tol=1e-9) and vab1 > 0
            truth = {"load_current": abs(i)}
            t = truth["load_current"]
            methods = [
                Method("analyzer_current_times_ratio", [
                    ReadingSpec("I1", "power_analyzer", "POWER", P_CH1, "I")], _i_method(a),
                    description="I_secondary = a * I_primary (line-to-line voltage ratio)"),
                Method("clamp_current_times_ratio", [
                    ReadingSpec("I1", "clamp_meter", "IAC", P_IA)], _i_method(a)),
            ]
            traps = [
                Trap("ratio_inverted", t / a ** 2, "divided by the ratio instead of multiplying", True),
                Trap("per_unit_base", t * f, "per-unit route with the secondary NAMEPLATE voltage as base", True),
            ] + generic_traps(t)
            for tr in traps:
                if tr.tag == "sqrt3_line_phase" and tr.value > t:
                    tr.note = "used the Delta-Y winding turns ratio (sqrt3 * a) as the line-current ratio"
            q = Q_I
            access = "You can access ONLY the T1 primary side (the secondary switchgear is locked out)."
            ask = "Find the RMS line current drawn by the load on the T1 secondary side."
        prompt = (f"{oneline}\n{plate}\n{base}\n{access}\n\n{ask}\n\n" + answer_format_block([q]))
        return Variant(self.task_id, seed, prompt, probes, [q], truth, {}, methods, {q.key: traps}, hidden)
