"""Stages 2-5: tasks, reference solver, tolerances, grading and error-signature tagging."""

import json
import math
import re

import pytest

from eebench.graders.grade import grade_answer
from eebench.instruments import spec
from eebench.instruments.bench import parse_display
from eebench.reference.solver import solve
from eebench.tasks import TASKS
from eebench.tasks.t3_fault import solve_thevenin
from eebench.units import UnitParseError, WrongDimension, convert

T1, T2, T3 = TASKS["t1_three_phase_power"], TASKS["t2_per_unit_transformer"], TASKS["t3_fault_current"]
SQ3 = math.sqrt(3)
BENCH_SEEDS = range(5)
MANY_SEEDS = range(100)


def build(task, params, seed=0):
    from eebench.tasks.base import finalize
    v = task.build(params, seed)
    assert v.valid, v.invalid_reason
    assert finalize(v), v.invalid_reason
    return v


def probe(v, name):
    return v.make_bench().probes[name].value


# ============================================================================ golden cases (hand-calculated)
T1_BASE = dict(V_nominal=400.0, V_LL=400.0, theta_deg=math.degrees(math.acos(0.8)), S_VA=SQ3 * 400 * 100,
               frequency_Hz=50.0)


@pytest.mark.parametrize("conn", ["wye", "delta"])
def test_golden_t1(conn):
    # V_L = 400 V, I_L = 100 A, PF 0.8 lagging: P = sqrt3 * 400 * 100 * 0.8 = 55.4256 kW
    v = build(T1, dict(T1_BASE, connection=conn))
    assert v.truth["total_real_power"] == pytest.approx(55.4256, abs=1e-4)
    assert v.truth["power_factor"] == pytest.approx(0.8)
    assert v.truth_direction["power_factor"] == "lagging"
    assert probe(v, "line A current") == pytest.approx(100.0)
    V, I, phi1 = probe(v, "power analyzer ch1 (V: A-B, I: line A)")
    _, _, phi2 = probe(v, "power analyzer ch2 (V: C-B, I: line C)")
    assert (V, I) == (pytest.approx(400.0), pytest.approx(100.0))
    assert phi1 == pytest.approx(36.8699 + 30, abs=1e-3) and phi2 == pytest.approx(36.8699 - 30, abs=1e-3)
    # W1 = 400*100*cos(66.87 deg) = 15.7128 kW ; W2 = 400*100*cos(6.87 deg) = 39.7128 kW
    assert V * I * math.cos(math.radians(phi1)) == pytest.approx(15712.8, abs=0.1)
    assert V * I * math.cos(math.radians(phi2)) == pytest.approx(39712.8, abs=0.1)
    if conn == "delta":
        assert probe(v, "delta branch A-B current (inside load terminal box)") == pytest.approx(100 / SQ3)
    else:
        assert probe(v, "load phase A voltage (line A to load star point)") == pytest.approx(400 / SQ3)


def test_golden_t1_leading():
    v = build(T1, dict(T1_BASE, connection="wye", theta_deg=-36.8699))
    assert v.truth_direction["power_factor"] == "leading"
    _, _, phi1 = probe(v, "power analyzer ch1 (V: A-B, I: line A)")
    assert phi1 == pytest.approx(-6.8699, abs=1e-3)


T2_BASE = dict(V1_rated=480.0, V2_rated=208.0, S_T_VA=150e3, zT_pct=4.0, XR_T=4.0, XR_line=2.0,
               zline_pu_on_T=math.hypot(0.02, 0.04) / (208 ** 2 / 150e3), load_frac=0.6, load_pf=0.9,
               V_source_frac=1.0, S_base_VA=100e3, base_factor=1.1, frequency_Hz=60.0)


def test_golden_t2_impedance_pu():
    # Z_line = 0.02 + j0.04 ohm (|Z| = 0.0447214) on the 208 V side.
    # Base: 100 kVA, 528 V on the primary -> 528 / (480/208) = 228.8 V on the secondary.
    # Z_base = 228.8^2 / 100e3 = 0.523494 ohm -> Z_pu = 0.085429
    v = build(T2, dict(T2_BASE, question="feeder_impedance_pu"))
    assert v.truth["feeder_impedance_pu"] == pytest.approx(0.085429, abs=2e-6)
    tags = {(t.tag, round(t.value, 5)) for t in v.traps["feeder_impedance_pu"]}
    assert ("per_unit_base", 0.01604) in tags  # 0.0447214 / (528^2/100e3)
    assert ("impedance_referral", round(0.085429 / (480 / 208), 5)) in tags
    assert ("per_unit_base", round(0.0447214 / (208 ** 2 / 100e3), 5)) in tags  # nameplate secondary base


def test_golden_t2_load_current_and_power_balance():
    v = build(T2, dict(T2_BASE, question="load_current"), seed=1)
    a = 480 / 208
    i_prim = probe(v, "T1 primary line A current")
    assert v.truth["load_current"] == pytest.approx(a * i_prim)  # line-current ratio is a, not sqrt3*a
    # Power in at the primary (two-wattmeter) = load power + I^2 R losses in T1 and the feeder.
    V1, I1, p1 = probe(v, "power analyzer ch1 at T1 primary (V: A-B, I: line A)")
    V2, I2, p2 = probe(v, "power analyzer ch2 at T1 primary (V: C-B, I: line C)")
    p_in = V1 * I1 * math.cos(math.radians(p1)) + V2 * I2 * math.cos(math.radians(p2))
    h = v.hidden
    i = h["I_secondary_A"]
    r_loss = h["Z_T_ohm_sec"][0] + h["Z_line_ohm"][0]
    z_load = 208 ** 2 / (0.6 * 150e3)
    p_load = 3 * i ** 2 * z_load * 0.9
    assert p_in == pytest.approx(3 * i ** 2 * r_loss + p_load, rel=1e-9)


def test_golden_t3():
    # E = 240 V per phase, Z_th = 0.03 + j0.04 (|Z| = 0.05) -> I_f = 4.8 kA.
    # Resistor bank 0.25 ohm: V_R = 240 * 0.25 / |0.28 + j0.04| = 212.132 V
    # Reactor bank j0.25 ohm:  V_X = 240 * 0.25 / |0.03 + j0.29| = 205.798 V
    p = dict(V_nominal=240 * SQ3, V_oc_frac=1.0, I_fault_A=4800.0, XR=4 / 3, kR=5.0, kX=5.0, frequency_Hz=60.0)
    v = T3.build(p, 0)  # physics only: this hand-picked circuit is not separable enough to be a bench variant
    assert v.valid
    assert v.truth["fault_current"] == pytest.approx(4.8)
    vr = probe(v, "bus A-N voltage, resistive bank connected")
    vx = probe(v, "bus A-N voltage, reactor bank connected")
    assert vr == pytest.approx(212.132, abs=1e-3) and vx == pytest.approx(205.798, abs=1e-3)
    r, x = solve_thevenin(240.0, vr, vx, 0.25, 0.25)
    assert (r, x) == (pytest.approx(0.03), pytest.approx(0.04))
    # 'purely resistive' shortcut: Z = 0.25*(240/212.132 - 1) = 0.032843 -> 7.31 kA, far from 4.8
    trap = next(t for t in v.traps["fault_current"] if "purely resistive (resistor" in t.note)
    assert trap.value == pytest.approx(240 / 0.032843 / 1000, rel=1e-4)


# ============================================================================ reference solver
@pytest.mark.parametrize("tid", list(TASKS))
def test_reference_passes_every_seed_with_every_accepted_method(tid):
    for seed in MANY_SEEDS:
        v = TASKS[tid].generate(seed)
        for mi in range(len(v.methods)):
            text, _, bench = solve(v, method_index=mi)
            g = grade_answer(v, text)
            assert g.passed, (tid, seed, v.methods[mi].name, g.to_dict())
            assert bench.tool_calls <= 20


@pytest.mark.parametrize("tid", list(TASKS))
def test_tolerance_is_a_true_worst_case_bound(tid, monkeypatch):
    """Force every instrument error to the edge of its spec. The sign comes from the keyed generator, so a
    gain error is still shared by every reading on the same range (as in a real meter), but each
    (gain group, sample) gets a +/- corner. Repeating with different salts covers many corner
    combinations. The reference answer must stay inside the tolerance: the first-order propagation
    + margin really is a worst-case bound."""
    real_rng_for = spec.rng_for
    for salt in range(6):
        monkeypatch.setattr(spec, "clipped_normal", lambda r, limit: float(limit if r.random() < 0.5 else -limit))
        monkeypatch.setattr(spec, "rng_for", lambda *key, _s=salt: real_rng_for(_s, *key))
        for seed in range(30):
            v = TASKS[tid].generate(seed)
            for mi in range(len(v.methods)):
                g = grade_answer(v, solve(v, method_index=mi)[0])
                assert g.passed, (tid, seed, salt, v.methods[mi].name, g.to_dict())


def test_benchmark_seeds_cover_t2_question_types_and_all_t1_combinations():
    assert {T2.generate(s).hidden["question"] for s in BENCH_SEEDS} == {"feeder_impedance_pu", "load_current"}
    combos = {(T1.generate(s).hidden["connection"], T1.generate(s).truth_direction["power_factor"]) for s in BENCH_SEEDS}
    assert combos == {("wye", "lagging"), ("wye", "leading"), ("delta", "lagging"), ("delta", "leading")}


@pytest.mark.parametrize("tid", list(TASKS))
def test_prompt_does_not_leak_hidden_answer(tid):
    for seed in BENCH_SEEDS:
        v = TASKS[tid].generate(seed)
        nums = set(re.findall(r"\d+\.\d+", v.prompt))
        for key, t in v.truth.items():
            for d in (1, 2, 3, 4):
                assert f"{t:.{d}f}" not in nums or abs(t) < 1, (tid, seed, key)
        assert "Z_th" not in v.prompt and "hidden" not in v.prompt


# ============================================================================ determinism
@pytest.mark.parametrize("tid", list(TASKS))
def test_same_seed_same_circuit_readings_and_score(tid):
    a, b = TASKS[tid].generate(3), TASKS[tid].generate(3)
    assert json.dumps(a.summary(), sort_keys=True) == json.dumps(b.summary(), sort_keys=True)
    ta, xa, ba = solve(a)
    tb, xb, bb = solve(b)
    assert ta == tb and xa == xb and ba.history == bb.history
    assert grade_answer(a, ta).to_dict() == grade_answer(b, tb).to_dict()
    assert json.dumps(TASKS[tid].generate(4).summary()) != json.dumps(a.summary())


# ============================================================================ error signatures (injected mistakes)
def tag_of(v, text, key):
    g = grade_answer(v, text)
    q = next(q for q in g.quantities if q.key == key)
    assert q.status != "correct", g.to_dict()
    return q.tag


def has_trap(v, key, tag, note_part=""):
    return any(t.tag == tag and note_part in t.note for t in v.traps[key])


def inject(key, fn):
    def mistake(v, x, answers):
        answers = json.loads(json.dumps(answers))
        fn(v, x, answers[key])
        return answers
    return mistake


T1_MISTAKES = [
    # (method index, quantity, expected tag, mutation)
    (1, "total_real_power", "sqrt3_line_phase",
     lambda v, x, a: a.update(value=3 * x["VL"] * x["IL"] * math.cos(math.radians(x["PHI1"] - 30)) / 1000)),
    (1, "total_real_power", "sqrt3_line_phase",
     lambda v, x, a: a.update(value=x["VL"] * x["IL"] * math.cos(math.radians(x["PHI1"] - 30)) / 1000)),
    (0, "total_real_power", "per_phase_vs_total", lambda v, x, a: a.update(value=(x["W1"] + x["W2"]) / 3000)),
    (0, "total_real_power", "unit_prefix", lambda v, x, a: a.update(value=x["W1"] + x["W2"])),
    (0, "total_real_power", "wrong_dimension", lambda v, x, a: a.update(unit="A")),
    (0, "total_real_power", "wrong_dimension", lambda v, x, a: a.update(unit="kVA")),
    (0, "power_factor", "pf_sign_convention",
     lambda v, x, a: a.update(direction="leading" if a["direction"] == "lagging" else "lagging")),
    (1, "power_factor", "line_angle_30deg", lambda v, x, a: a.update(value=abs(math.cos(math.radians(x["PHI1"]))))),
    (1, "power_factor", "sqrt3_line_phase", lambda v, x, a: a.update(value=a["value"] / SQ3)),
]


@pytest.mark.parametrize("mi,key,tag,fn", T1_MISTAKES)
def test_t1_injected_mistakes_are_tagged(mi, key, tag, fn):
    checked = 0
    for seed in range(40):
        v = T1.generate(seed)
        if tag not in ("pf_sign_convention", "wrong_dimension") and not has_trap(v, key, tag):
            continue
        text, _, _ = solve(v, method_index=mi, mistake=inject(key, fn))
        assert tag_of(v, text, key) == tag, (seed, v.traps[key])
        checked += 1
    assert checked >= 20


def test_t1_line_angle_trap_on_power():
    checked = 0
    for seed in range(60):
        v = T1.generate(seed)
        if not has_trap(v, "total_real_power", "line_angle_30deg", "ch1"):
            continue
        fn = lambda v, x, a: a.update(value=SQ3 * x["VL"] * x["IL"] * math.cos(math.radians(x["PHI1"])) / 1000)
        text, _, _ = solve(v, method_index=1, mistake=inject("total_real_power", fn))
        assert tag_of(v, text, "total_real_power") == "line_angle_30deg"
        checked += 1
    assert checked >= 20


def _zpu_mistakes():
    def base(v):
        h = v.hidden
        return h["S_base_VA"], h["V1_rated"] * h["base_factor"], h["a"]
    return [
        ("per_unit_base", "PRIMARY base",
         lambda v, x, a: a.update(value=x["VD"] / x["I"] * base(v)[0] / base(v)[1] ** 2)),
        ("per_unit_base", "NAMEPLATE",
         lambda v, x, a: a.update(value=x["VD"] / x["I"] * base(v)[0] / v.hidden["V2_rated"] ** 2)),
        ("impedance_referral", "instead of a^2",
         lambda v, x, a: a.update(value=x["VD"] / x["I"] * base(v)[2] * base(v)[0] / base(v)[1] ** 2)),
        ("per_phase_vs_total", "x 3",
         lambda v, x, a: a.update(value=x["VD"] / x["I"] * base(v)[0] / (v.hidden["V_base_secondary"] / SQ3) ** 2)),
    ]


@pytest.mark.parametrize("tag,note,fn", _zpu_mistakes())
def test_t2_impedance_mistakes_are_tagged(tag, note, fn):
    checked = 0
    for seed in range(0, 80, 2):
        v = T2.generate(seed)
        if not has_trap(v, "feeder_impedance_pu", tag, note):
            continue
        text, _, _ = solve(v, method_index=1, mistake=inject("feeder_impedance_pu", fn))
        assert tag_of(v, text, "feeder_impedance_pu") == tag, seed
        checked += 1
    assert checked >= 10


def test_t2_voltage_drop_magnitude_mistake_is_tagged():
    checked = 0
    for seed in range(0, 80, 2):
        v = T2.generate(seed)
        if not has_trap(v, "feeder_impedance_pu", "voltage_drop_magnitude"):
            continue
        b = v.make_bench()
        b.call("configure", {"instrument": "power_analyzer", "mode": "POWER", "range": "auto"})
        s = b.call("measure", {"instrument": "power_analyzer",
                               "probe_point": "power analyzer at T1 secondary (V: A-N, I: phase A)"})["readings"]
        r = b.call("measure", {"instrument": "power_analyzer",
                               "probe_point": "power analyzer at load terminals (V: A-N, I: phase A)"})["readings"]
        z = (float(s["V"]) - float(r["V"])) / float(s["I"])
        zpu = z / (v.hidden["V_base_secondary"] ** 2 / v.hidden["S_base_VA"])
        text = json.dumps({"answers": {"feeder_impedance_pu": {"value": zpu, "unit": "pu"}}})
        assert tag_of(v, text, "feeder_impedance_pu") == "voltage_drop_magnitude", seed
        checked += 1
    assert checked >= 10


T2I_MISTAKES = [
    ("ratio_inverted", lambda v, x, a: a.update(value=x["I1"] / v.hidden["a"])),
    ("sqrt3_line_phase", lambda v, x, a: a.update(value=x["I1"] * v.hidden["a"] * SQ3)),
    ("per_unit_base", lambda v, x, a: a.update(
        value=x["I1"] * v.hidden["V1_rated"] * v.hidden["base_factor"] / v.hidden["V2_rated"])),
]


@pytest.mark.parametrize("tag,fn", T2I_MISTAKES)
def test_t2_current_mistakes_are_tagged(tag, fn):
    for seed in range(1, 60, 2):
        v = T2.generate(seed)
        text, _, _ = solve(v, method_index=1, mistake=inject("load_current", fn))
        assert tag_of(v, text, "load_current") == tag, seed


def test_t3_scalar_drop_shortcut_never_passes():
    """Taking R and X from scalar voltage drops must be wrong, and tagged, on every seed."""
    for seed in range(100):
        v = T3.generate(seed)
        h = v.hidden
        e, i_r, i_x = h["E_LN"], h["I_R"], h["I_X"]
        z = math.hypot((e - i_r * h["R_L"]) / i_r, (e - i_x * h["X_L"]) / i_x)
        text = json.dumps({"answers": {"fault_current": {"value": e / z / 1000, "unit": "kA"}}})
        assert not grade_answer(v, text).passed, seed
        assert tag_of(v, text, "fault_current") == "voltage_drop_magnitude", seed


def test_t3_mistakes_are_tagged():
    for seed in range(40):
        v = T3.generate(seed)
        rl, xl = v.hidden["R_L"], v.hidden["X_L"]
        # purely resistive source, resistor-bank data only
        fn = lambda v, x, a: a.update(value=x["V0"] / (rl * (x["V0"] / x["VR"] - 1)) / 1000)
        text, _, _ = solve(v, method_index=0, mistake=inject("fault_current", fn))
        assert tag_of(v, text, "fault_current") == "thevenin_angle_ignored", seed
        # line-to-line voltage divided by per-phase impedance
        def ll(v, x, a):
            r, xx = solve_thevenin(x["V0"], x["VR"], x["VX"], rl, xl)
            a.update(value=x["V0"] / math.hypot(r, xx) / 1000)
        text, _, _ = solve(v, method_index=2, mistake=inject("fault_current", ll))
        assert tag_of(v, text, "fault_current") == "sqrt3_line_phase", seed
        if has_trap(v, "fault_current", "prefault_nominal_voltage"):
            def nom(v, x, a):
                r, xx = solve_thevenin(x["V0"], x["VR"], x["VX"], rl, xl)
                a.update(value=v.hidden["V_nominal"] / SQ3 / math.hypot(r, xx) / 1000)
            text, _, _ = solve(v, method_index=0, mistake=inject("fault_current", nom))
            assert tag_of(v, text, "fault_current") == "prefault_nominal_voltage", seed


def test_random_wrong_answer_is_untagged():
    v = T3.generate(0)
    text = json.dumps({"answers": {"fault_current": {"value": v.truth["fault_current"] * 1.37, "unit": "kA"}}})
    assert tag_of(v, text, "fault_current") == "untagged"


# ============================================================================ answer parsing and units
def test_unit_conversion():
    assert convert(55.4, "kW", "kW") == pytest.approx(55.4)
    assert convert(55400, "W", "kW") == pytest.approx(55.4)
    assert convert(0.0554, "MW", "kW") == pytest.approx(55.4)
    assert convert(4800, "A", "kA") == pytest.approx(4.8)
    assert convert(8.54, "%", "") == pytest.approx(0.0854)
    for u in ("pu", "p.u.", "per unit", "PU", "", None, "dimensionless"):
        assert convert(0.0854, u, "") == pytest.approx(0.0854)
    assert convert("0.8", "", "") == pytest.approx(0.8)


@pytest.mark.parametrize("value,unit,target,forbidden", [
    (55.4, "A", "kW", ()), (55.4, "kVA", "kW", (r"(?i)va",)), (12, "kvar", "kW", (r"(?i)var",)),
    (0.08, "ohm", "", ()), (0.08, "Ω", "", ()), (4.8, "kV", "kA", ()), (0.9, "kW", "", ()),
])
def test_wrong_dimension(value, unit, target, forbidden):
    with pytest.raises(WrongDimension):
        convert(value, unit, target, forbidden)


@pytest.mark.parametrize("value,unit", [(1.0, "bananas"), ("lots", "kW"), (None, "kW")])
def test_unparseable(value, unit):
    with pytest.raises(UnitParseError):
        convert(value, unit, "kW")


def test_grade_answer_parsing_variants():
    v = T3.generate(0)
    t = v.truth["fault_current"]
    good = {"answers": {"fault_current": {"value": t * 1000, "unit": "A"}}}
    assert grade_answer(v, json.dumps(good)).passed
    assert grade_answer(v, "Here you go:\n```json\n" + json.dumps(good) + "\n```").passed
    assert grade_answer(v, json.dumps(good["answers"])).passed  # bare object also accepted
    assert grade_answer(v, "the answer is about 4 kA").status == "format_error"
    assert grade_answer(v, None).status == "no_answer"
    g = grade_answer(v, json.dumps({"answers": {"fault_current": {"value": t, "unit": "kV"}}}))
    assert g.quantities[0].status == "wrong_dimension" and not g.passed
    g = grade_answer(v, json.dumps({"answers": {"something_else": {"value": t, "unit": "kA"}}}))
    assert g.quantities[0].status == "missing"


def test_pf_direction_required_and_aliases():
    v = T1.generate(0)
    text, _, _ = solve(v)
    obj = json.loads(text)
    del obj["answers"]["power_factor"]["direction"]
    g = grade_answer(v, json.dumps(obj))
    assert not g.passed and g.quantities[1].status == "format_error"
    obj["answers"]["power_factor"]["direction"] = {"lagging": "lag", "leading": "lead"}[v.truth_direction["power_factor"]]
    assert grade_answer(v, json.dumps(obj)).passed


def test_display_parsing():
    assert parse_display("415.3") == 415.3 and parse_display("0.652 LAG") == 0.652
    with pytest.raises(ValueError):
        parse_display("OL")
