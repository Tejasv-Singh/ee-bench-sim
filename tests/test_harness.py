"""Stage 6: the agent loop, limits and logging, against a scripted fake client (no network)."""

import json
from types import SimpleNamespace as NS

from eebench.harness.agent import EpisodeConfig, run_episode
from eebench.harness.run import main as run_main
from eebench.reference.solver import solve
from eebench.tasks import TASKS


def tool_call(i, name, args):
    return NS(id=f"call_{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))


def response(content="", calls=None, finish="stop"):
    msg = NS(content=content, tool_calls=calls)
    usage = NS(prompt_tokens=100, completion_tokens=50, completion_tokens_details=None, model_extra={"cost": 0})
    return NS(choices=[NS(message=msg, finish_reason=finish)], usage=usage)


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"])))
        return self.script.pop(0)


FAST = EpisodeConfig(min_seconds_between_requests=0.0)


def test_episode_reaches_correct_answer_and_logs_everything():
    v = TASKS["t3_fault_current"].generate(0)
    ref_text, _, ref_bench = solve(v)
    calls = [tool_call(i, h["tool"], h["args"]) for i, h in enumerate(ref_bench.history)]
    script = [response(calls=calls[:2]), response(calls=calls[2:]), response(content=ref_text)]
    client = FakeClient(script)
    rec = run_episode(client, "fake/model", v, FAST)
    assert rec["status"] == "pass" and rec["passed"]
    assert rec["tool_calls_used"] == len(calls)
    tool_steps = [s for s in rec["steps"] if s["type"] == "tool"]
    assert [s["result"] for s in tool_steps] == [h["result"] for h in ref_bench.history]
    for k in ("model", "task_id", "seed", "bench_version", "grade", "tags", "final_text", "usage"):
        assert k in rec
    # tool results were fed back to the model with matching ids
    last = client.requests[-1]
    assert sum(m["role"] == "tool" for m in last) == len(calls)
    json.dumps(rec)  # JSONL-serialisable


def test_tool_budget_exceeded_is_a_failure():
    v = TASKS["t1_three_phase_power"].generate(0)
    spam = [tool_call(i, "list_probe_points", {}) for i in range(25)]
    rec = run_episode(FakeClient([response(calls=spam)]), "fake/model", v, FAST)
    assert rec["status"] == "limit_exceeded" and not rec["passed"]
    assert rec["tool_calls_used"] == 20


def test_token_budget_and_truncation():
    v = TASKS["t1_three_phase_power"].generate(0)
    cfg = EpisodeConfig(min_seconds_between_requests=0.0, max_total_tokens=100)
    script = [response(calls=[tool_call(0, "list_instruments", {})]), response(calls=[tool_call(1, "list_instruments", {})])]
    rec = run_episode(FakeClient(script), "fake/model", v, cfg)
    assert rec["status"] == "limit_exceeded" and "token" in rec["end_reason"]
    rec = run_episode(FakeClient([response(content='{"answers": {', finish="length")]), "fake/model", v, FAST)
    assert rec["status"] == "limit_exceeded"


def test_bad_tool_arguments_reported_not_crashing():
    v = TASKS["t2_per_unit_transformer"].generate(1)
    bad = NS(id="x", type="function", function=NS(name="measure", arguments="{not json"))
    script = [response(calls=[bad]), response(content="I give up")]
    rec = run_episode(FakeClient(script), "fake/model", v, FAST)
    tool = next(s for s in rec["steps"] if s["type"] == "tool")
    assert tool["result"]["ok"] is False
    assert rec["status"] == "format_error"


def test_wrong_answer_is_tagged_in_log():
    v = TASKS["t2_per_unit_transformer"].generate(1)  # load-current question
    ans = {"answers": {"load_current": {"value": v.truth["load_current"] / v.hidden["a"] ** 2, "unit": "A"}}}
    rec = run_episode(FakeClient([response(content=json.dumps(ans))]), "fake/model", v, FAST)
    assert rec["tags"] == ["ratio_inverted"]


def test_runner_refuses_paid_models_and_needs_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert run_main(["--models", "x/y:free", "--out", str(tmp_path / "r.jsonl")]) == 2
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert run_main(["--models", "openai/some-paid-model", "--out", str(tmp_path / "r.jsonl")]) == 2


def test_reference_run_writes_jsonl_and_resumes(tmp_path):
    out = tmp_path / "ref.jsonl"
    assert run_main(["--reference", "--seeds", "0-1", "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert len(lines) == 6 and all(json.loads(l)["passed"] for l in lines)
    assert run_main(["--reference", "--seeds", "0-1", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 6  # nothing re-run
