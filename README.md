# ee-bench-sim

A small benchmark that tests language models on power-systems measurement work. It is inspired by the
public description of FrontierEE Bench, where models operate real lab instruments. There is no physical
bench here. Each task hides a randomized circuit behind **simulated instruments**. The model can only call
tools to configure instruments and take readings, then it has to compute an engineering answer from what
it measured.

The goal is to show **where** models fail, not only how often. Every wrong answer is checked against the
exact values that specific, named engineering mistakes would produce for that circuit, such as line
voltage used as phase voltage, or an impedance referred with the turns ratio instead of its square.

## Run it in 3 commands

```powershell
pip install -r requirements.txt
python -m pytest
python -m eebench.harness.run --models nvidia/nemotron-3-ultra-550b-a55b:free nvidia/nemotron-3.5-lightning:free
```

Then `python scripts/report.py` rebuilds `REPORT.md` from the logs in `runs/`.

- The third command needs `OPENROUTER_API_KEY` set. A free OpenRouter account works, with no credits
  needed. The runner is **zero-spend**: it refuses model ids without `:free`, asks OpenRouter to report the
  cost of every request, and aborts if any cost is non-zero.
- Free models are limited to 20 requests/minute and, without purchased credits, **50 requests/day**. One
  model turn is one request, so a full run spans several days. When the daily quota runs out the runner
  stops cleanly. Re-run the same command later and it resumes, skipping finished episodes.
  `python -m eebench.harness.run --check-quota` shows today's allowance.
- `python -m eebench.harness.run --reference` runs the deterministic reference solver through the same
  tool API (no network).
- Any OpenAI-compatible endpoint works: use `--base-url` and `--api-key-env`.
- On Windows, set `PYTHONIOENCODING=utf-8` if the console complains about Unicode.

## The tasks

| Task | Hidden circuit | Question | Traps it probes |
|---|---|---|---|
| **T1 three-phase power** | Balanced wye or delta load on a 3-wire supply, PF lagging or leading | Total kW and PF (lag/lead) | √3 line/phase, ×3 per-phase/total, reading a line-to-line wattmeter channel's PF (θ±30°) as the load PF, PF sign |
| **T2 per-unit across a transformer** | Source → Δ/Y transformer → feeder → load. You can reach only one side | Even seeds: feeder impedance in pu on a base stated on the *other* side. Odd seeds: load current on the *other* side | Referral with a instead of a², wrong base voltage (nameplate vs. transferred base), inverted ratio, Δ-Y winding ratio (√3·a) used as the line ratio, scalar voltage-drop subtraction |
| **T3 bolted fault current** | LV bus behind an unknown Thevenin source (R + jX), with switchable calibrated resistor and reactor test loads | Symmetrical 3-phase fault current in kA | Source impedance treated as purely R or purely X, scalar voltage-drop subtraction, √3, nominal instead of measured prefault voltage |

Each task has as many seeded variants as you want. The benchmark uses seeds 0–4 (Task 1 assigns wye/delta and lagging/leading by seed, so these five cover all four combinations; Task 2 alternates its two question types). The same seed always gives
the same circuit, the same readings for the same sequence of calls, and the same score.

## Instruments

| Instrument | Modes / ranges | Accuracy |
|---|---|---|
| `dmm` | VAC/VDC 6, 60, 600, 1000 V; IAC/IDC 0.6, 6, 10 A (series only) | VAC ±(0.8% + 3 counts) |
| `clamp_meter` | IAC/IDC 60, 600, 1000 A | IAC ±(2.0% + 5 counts) |
| `power_analyzer` | V 150–1000 V, I 5–1000 A; returns V, I, P, Q, PF, PHASE per channel | V 0.1%, I 0.3%, P 0.4%, Q 0.6% (+5 counts), PF ±0.003, phase ±0.1° |

- **Tools:** `list_instruments()`, `list_probe_points()`, `configure(instrument, mode, range)` (range may be
  `auto`), and `measure(instrument, probe_point)`.
- **Probe points:** each instrument connects only to probe points of a matching kind: a voltage pair, a
  conductor (clamp only), or a pre-wired analyzer channel.
- **Invalid calls:** an unknown instrument, mode, range or probe point, a wrong probe kind, or measuring
  before configuring each returns a clear error and still counts against the budget.
- **Limits per episode:** 20 tool calls and a configurable token budget. Exceeding either ends the episode
  as a failure.

**Error model.** A spec of ±(p% of reading + n counts) is simulated in two parts:

- A **systematic gain error**, drawn once per (seed, instrument, quantity, range) within ±p%. Like a real
  meter's calibration error, it is the same every time you use that range, so a ratio of two readings on
  one range is much more accurate than either reading alone. T3 depends on this.
- A **random error** within n counts on each reading, followed by quantization to the display resolution.

The total error never exceeds the datasheet spec. Above full scale the display reads `OL`.

## Grading

**Answers.** The final message must contain
`{"answers": {"<key>": {"value": <number>, "unit": "<unit>"}}}`. Power factor also needs
`"direction": "lagging" | "leading"`. Units are parsed with pint and converted to the grading unit:
W/kW/MW, A/kA, and pu, `%` or dimensionless. A dimensionally wrong unit fails, and so do kVA or kvar
given for real power.

**Tolerance.** For each variant, the tolerance is the measurement uncertainty propagated from the
instrument specs through the calculation:

```
tol(f) = Σ_gain-groups (p_g/100)·|Σ_{i∈g} ∂f/∂x_i · x_i|   +   Σ_i |∂f/∂x_i| · n_i · res_i
```

- Derivatives are taken by finite differences at the true readings.
- A gain group is (instrument, quantity, range). Readings in one group share the gain error, which is
  why ratios cancel.
- Each task lists several **accepted measurement methods**, e.g. two-wattmeter, or DMM + clamp + phase.
  The variant's tolerance is the **maximum** over those methods, so any competent measurement path is
  graded fairly.
- A margin is added on top: 1% of the true value, or 0.005 for power factor.

Three checks back this up:

- **Truth self-check:** each method must reproduce the hidden truth exactly from noise-free readings.
  Variant generation fails loudly if it doesn't.
- **Worst-case bound:** a test forces every instrument error to the edge of its spec and checks that the
  reference answer still passes. That makes the tolerance a real worst-case bound, not an estimate.
- **Separability:** a variant is regenerated if a required trap value falls inside the truth band, or if
  two traps with different tags overlap. A tag is therefore never ambiguous.

**Error signatures.** When an answer is wrong, it is compared with each trap value for that exact circuit.
The match window is the tolerance, scaled to the trap value.

| Tag | Meaning |
|---|---|
| `sqrt3_line_phase` | ≈ truth × √3 or ÷ √3. This includes the Δ-Y winding ratio used as the line ratio, and PF = P/(3·V_L·I_L) |
| `per_phase_vs_total` | ≈ truth × 3 or ÷ 3 |
| `impedance_referral` | Impedance referred with the turns ratio a instead of a², or in the wrong direction |
| `per_unit_base` | Wrong base voltage: the other side's base, or the nameplate voltage instead of the base transferred through the ratio |
| `pf_sign_convention` | PF magnitude right, lagging/leading wrong |
| `line_angle_30deg` | A wattmeter channel's line-to-line PF (θ ± 30°) used as the load PF |
| `ratio_inverted` | Divided by the voltage ratio instead of multiplying |
| `voltage_drop_magnitude` | \|Z\| from (\|V_send\| − \|V_recv\|)/I instead of the phasor drop (in T3, R and X each from (E − \|V\|)/I) |
| `thevenin_angle_ignored` | Source impedance treated as purely resistive or purely reactive |
| `prefault_nominal_voltage` | Nominal voltage used instead of the measured open-circuit voltage |
| `unit_prefix` | ≈ truth × 1000 or ÷ 1000 |
| `wrong_dimension` | The unit has the wrong dimension |
| `untagged` | Wrong, matching none of the above |

**Reference solver.** `eebench/reference/solver.py` is a deterministic agent that uses the same tool API. It
measures what the task's primary method needs and computes the answer. Tests require it to pass every
seed tried (100 per task) with **every** accepted method. If it ever fails, the task or the grader is wrong.

## Logs

`runs/*.jsonl` holds one record per episode with these fields:

- `bench_version`, `model`, `task_id`, `seed`
- every assistant turn, every tool call and its result
- the final text, the per-quantity grade with truth, tolerance and tag
- token usage, request count and reported cost

`scripts/report.py` builds `REPORT.md` only from these files.

## Adding a task

1. Create `eebench/tasks/t4_<name>.py` with a `Task` subclass:
   - `sample_params(rng, seed)`: draw the hidden circuit's parameters.
   - `build(params, seed)`: solve the circuit with phasors and return a `Variant` with:
     - **probe points**, each a `ProbePoint` with its kind and true value. Analyzer channels take
       `(V, I, lag angle)`.
     - **quantities**: a `QuantitySpec` per quantity, with its unit and whether it is relative or absolute.
     - **truth**
     - **accepted methods**: a list of `ReadingSpec`s plus a `compute(readings)` function. The first
       method is what the reference solver does.
     - **traps**: a `Trap` per named mistake, with the value that mistake would give for this circuit.
       Use `generic_traps(truth)` for the √3, ×3 and ×1000 slips.
   - Return `Variant(..., valid=False)` for parameter draws that are physically unusable (e.g. a current
     beyond every range).
2. Register it in `eebench/tasks/__init__.py`.
3. Add a hand-calculated golden case and injected-mistake tests in `tests/`. The generic tests
   (reference passes all seeds, worst-case tolerance, determinism, no answer leakage in the prompt) pick
   up the new task automatically.

## Layout

```
eebench/instruments/  spec.py (ranges, accuracy, seeded error model), devices.py (DMM, clamp, analyzer), bench.py (tool API)
eebench/tasks/        base.py (data model, variant generation, trap filtering), t1_*, t2_*, t3_*
eebench/graders/      tolerance.py (uncertainty propagation), grade.py (parsing, units, pass/fail), signatures.py
eebench/reference/    solver.py (reference agent, mistake injection for tests)
eebench/harness/      tools.py (schemas, system prompt), agent.py (episode loop), run.py (CLI, resume, zero-spend guard)
scripts/report.py     REPORT.md generator
tests/                82 tests
```
