"""Stage 1: the simulated instruments behave like real ones and reject invalid calls."""

import pytest

from eebench.instruments.bench import Bench, EpisodeLimitExceeded, ProbePoint, parse_display
from eebench.instruments.devices import ANALYZER, CLAMP, CONDUCTOR, DMM, POWER, VOLTAGE
from eebench.instruments.spec import auto_range, auto_range_is_stable


def make_bench(seed=1, max_calls=200):
    probes = [
        ProbePoint("line A-B voltage", VOLTAGE, "", 415.0),
        ProbePoint("small voltage", VOLTAGE, "", 3.21),
        ProbePoint("line A current", CONDUCTOR, "", 312.5),
        ProbePoint("analyzer ch1", POWER, "", (415.0, 312.5, 36.87)),
        ProbePoint("analyzer big", POWER, "", (700.0, 50.0, 10.0)),
    ]
    return Bench(probes, seed=seed, task_id="unit", max_tool_calls=max_calls)


def ok(r):
    assert r["ok"], r
    return r


def test_dmm_reading_within_spec_over_many_seeds():
    acc = DMM.modes["VAC"].accuracy
    for seed in range(300):
        b = make_bench(seed)
        ok(b.call("configure", {"instrument": "dmm", "mode": "VAC", "range": "600 V"}))
        v = parse_display(ok(b.call("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"}))["reading"])
        assert abs(v - 415.0) <= acc.bound(415.0, 0.1) + 1e-9


def test_clamp_and_analyzer_within_spec():
    for seed in range(200):
        b = make_bench(seed)
        ok(b.call("configure", {"instrument": "clamp_meter", "mode": "IAC", "range": "auto"}))
        r = ok(b.call("measure", {"instrument": "clamp_meter", "probe_point": "line A current"}))
        assert r["range"] == "auto (600 A)"
        assert abs(float(r["reading"]) - 312.5) <= CLAMP.modes["IAC"].accuracy.bound(312.5, 0.1) + 1e-9
        ok(b.call("configure", {"instrument": "power_analyzer", "mode": "POWER", "range": "600V/1000A"}))
        rd = ok(b.call("measure", {"instrument": "power_analyzer", "probe_point": "analyzer ch1"}))["readings"]
        assert abs(float(rd["V"]) - 415.0) <= ANALYZER.accuracy["V"].bound(415, 0.01) + 1e-9
        assert abs(float(rd["PHASE"]) - 36.87) <= 0.1 + 1e-9
        assert rd["PF"].endswith("LAG")


def test_resolution_is_display_digits():
    b = make_bench()
    ok(b.call("configure", {"instrument": "dmm", "mode": "VAC", "range": "600"}))
    r = ok(b.call("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"}))["reading"]
    assert len(r.split(".")[1]) == 1  # 0.1 V resolution on the 600 V range
    ok(b.call("configure", {"instrument": "dmm", "mode": "VAC", "range": "6 V"}))
    r = ok(b.call("measure", {"instrument": "dmm", "probe_point": "small voltage"}))["reading"]
    assert len(r.split(".")[1]) == 3


def test_overload_reads_OL():
    b = make_bench()
    ok(b.call("configure", {"instrument": "dmm", "mode": "VAC", "range": "60 V"}))
    assert ok(b.call("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"}))["reading"] == "OL"
    ok(b.call("configure", {"instrument": "clamp_meter", "mode": "IAC", "range": "60 A"}))
    assert ok(b.call("measure", {"instrument": "clamp_meter", "probe_point": "line A current"}))["reading"] == "OL"
    ok(b.call("configure", {"instrument": "power_analyzer", "mode": "POWER", "range": "auto"}))
    rd = ok(b.call("measure", {"instrument": "power_analyzer", "probe_point": "analyzer big"}))["readings"]
    assert rd["V"] != "OL"  # auto picks 1000 V
    ok(b.call("configure", {"instrument": "power_analyzer", "mode": "POWER", "range": "600V/auto"}))
    rd = ok(b.call("measure", {"instrument": "power_analyzer", "probe_point": "analyzer big"}))["readings"]
    assert rd["V"] == "OL" and rd["P"] == "----" and rd["PF"] == "----"


def test_dc_mode_on_ac_signal_reads_near_zero():
    b = make_bench()
    ok(b.call("configure", {"instrument": "dmm", "mode": "VDC", "range": "600 V"}))
    v = float(ok(b.call("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"}))["reading"])
    assert abs(v) <= 0.2


@pytest.mark.parametrize("tool,args,needle", [
    ("measure", {"instrument": "oscilloscope", "probe_point": "line A current"}, "unknown instrument"),
    ("configure", {"instrument": "dmm", "mode": "OHMS", "range": "auto"}, "no mode"),
    ("configure", {"instrument": "dmm", "mode": "VAC", "range": "500 V"}, "invalid range"),
    ("configure", {"instrument": "dmm", "mode": "VAC", "range": "600 A"}, "ranges are in V"),
    ("configure", {"instrument": "power_analyzer", "mode": "POWER", "range": "600"}, "range must be"),
    ("configure", {"instrument": "dmm", "mode": "VAC"}, "missing"),
    ("configure", {"instrument": "dmm", "mode": "VAC", "range": 600}, "must be a string"),
    ("measure", {"instrument": "dmm", "probe_point": "line A-B voltage", "x": "1"}, "unexpected"),
    ("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"}, "not configured"),
    ("measure", {"instrument": "clamp_meter", "probe_point": "line AB voltage"}, "unknown probe point"),
    ("self_destruct", {}, "unknown tool"),
])
def test_invalid_calls_give_clear_errors(tool, args, needle):
    r = make_bench().call(tool, args)
    assert r["ok"] is False and needle in r["error"], r


def test_wrong_probe_kind_rejected():
    b = make_bench()
    ok(b.call("configure", {"instrument": "dmm", "mode": "IAC", "range": "10 A"}))
    r = b.call("measure", {"instrument": "dmm", "probe_point": "line A current"})
    assert not r["ok"] and "clamp_meter" in r["error"]
    ok(b.call("configure", {"instrument": "clamp_meter", "mode": "IAC", "range": "auto"}))
    r = b.call("measure", {"instrument": "clamp_meter", "probe_point": "line A-B voltage"})
    assert not r["ok"] and "voltage pair" in r["error"]
    r = b.call("measure", {"instrument": "clamp_meter", "probe_point": "analyzer ch1"})
    assert not r["ok"]


def test_tool_budget_counts_invalid_calls_and_ends_episode():
    b = make_bench(max_calls=3)
    b.call("list_instruments", {})
    b.call("bogus", {})
    r = b.call("list_probe_points", {})
    assert r["tool_calls_remaining"] == 0
    with pytest.raises(EpisodeLimitExceeded):
        b.call("list_probe_points", {})


def test_same_seed_same_readings_and_repeat_gives_fresh_noise():
    def run(seed):
        b = make_bench(seed)
        b.call("configure", {"instrument": "dmm", "mode": "VAC", "range": "auto"})
        return [b.call("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"})["reading"] for _ in range(8)]

    assert run(7) == run(7)
    assert run(7) != run(8)
    assert len(set(run(7))) > 1  # repeated measurements are not frozen


def test_gain_error_is_systematic_per_range():
    """Two different voltages read on the same range share the gain error: their ratio is far more
    accurate than the absolute spec (this is what makes the Thevenin task measurable)."""
    for seed in range(50):
        b = make_bench(seed)
        b.call("configure", {"instrument": "dmm", "mode": "VAC", "range": "600 V"})
        hi = float(b.call("measure", {"instrument": "dmm", "probe_point": "line A-B voltage"})["reading"])
        lo_probe = ProbePoint("lower", VOLTAGE, "", 373.5)
        b.probes["lower"] = lo_probe
        lo = float(b.call("measure", {"instrument": "dmm", "probe_point": "lower"})["reading"])
        assert abs(lo / hi - 0.9) < (0.3 + 0.3) / 373 * 1.01


def test_auto_range_helpers():
    m = DMM.modes["VAC"]
    assert auto_range(415, m.ranges, m.accuracy).full_scale == 600
    assert auto_range(1200, m.ranges, m.accuracy) is None
    assert auto_range_is_stable(415, m.ranges, m.accuracy)
    assert not auto_range_is_stable(59.9, m.ranges, m.accuracy)


def test_uncertainty_matches_spec():
    b = make_bench()
    u = b.uncertainty("dmm", "VAC", "line A-B voltage")
    assert u.true == 415.0 and u.pct == 0.8 and abs(u.rand - 0.3) < 1e-12 and u.group == ("dmm", "VAC", "600 V")
    u = b.uncertainty("power_analyzer", "POWER", "analyzer ch1", "P")
    assert u.group == ("power_analyzer", "P", "600 V/1000 A")
