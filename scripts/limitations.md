## Limitations

- **Simulated instruments, not a physical bench.** The instruments follow datasheet-style accuracy specs
  (systematic gain error per range plus random counts, finite resolution, overload), but there is no
  probe loading, noise pickup, harmonic content, wiring error, thermal drift or safety procedure. A model
  that does well here has shown it can reason about measurements. It has not shown it can work a real bench.
- **Idealised circuits.** Balanced, positive-sequence, sinusoidal steady state. No magnetizing branch in
  the transformer, no Delta-Y phase shift in the magnitudes asked for, and a constant-impedance load and
  linear Thevenin source.
- **Small sample.** 3 tasks × 5 seeds per model (cut from 10 to fit free-tier request limits). A difference of one or two episodes between models is
  not meaningful. The error tags show *how* a model fails better than they show *how often*.
- **Free-tier models and providers.** Runs used OpenRouter's free endpoints at temperature 0. Free
  endpoints can be served by different providers or quantisations over time, so a rerun may not reproduce
  the exact trajectories.
- **Tag coverage is by design, not exhaustive.** A tag is assigned only when a wrong answer matches the
  value that a specific, named mistake produces for that exact circuit. Anything else is `untagged`.
  Some optional traps are dropped from individual variants when they cannot be told apart from the truth
  band or from another tag (listed per variant in `Variant.dropped_traps`).
