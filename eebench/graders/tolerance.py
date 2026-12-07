"""Tolerance = measurement uncertainty propagated from the instrument specs through a calculation.

For one accepted measurement method f(x_1..x_n) evaluated at the TRUE readings x_i:

  tol(f) = sum over gain groups g of  (p_g/100) * | sum_{i in g} (df/dx_i) * x_i |      (systematic part)
         + sum over readings i of     | df/dx_i | * n_i * res_i                          (random part)

A gain group is (instrument, quantity, range): readings taken on the same range share the same
calibration gain error, so it partly cancels in ratios (and adds coherently in sums). Derivatives
are central finite differences. This is the first-order worst case of the error model in
eebench/instruments/spec.py.

The variant's tolerance for a quantity is the MAX over all accepted methods (so any competent
measurement path is graded fairly), plus a fixed margin: 1% of the true value for ordinary
quantities, 0.005 absolute for power factor.
"""

from __future__ import annotations

from collections import defaultdict


def propagate(bench, method) -> tuple[dict[str, float], dict[str, float]]:
    """Returns (value_at_true_readings, uncertainty) per output quantity, for one method."""
    unc = {rs.key: bench.uncertainty(rs.instrument, rs.mode, rs.probe, rs.field, rs.range) for rs in method.readings}
    x0 = {k: u.true for k, u in unc.items()}
    f0 = method.compute(x0)
    deriv: dict[str, dict[str, float]] = {q: {} for q in f0}
    for k, x in x0.items():
        h = max(abs(x) * 1e-6, 1e-9)
        up, dn = dict(x0), dict(x0)
        up[k], dn[k] = x + h, x - h
        fu, fd = method.compute(up), method.compute(dn)
        for q in f0:
            deriv[q][k] = (fu[q] - fd[q]) / (2 * h)
    tol = {}
    for q in f0:
        groups: dict[tuple, float] = defaultdict(float)
        pct: dict[tuple, float] = {}
        rand = 0.0
        for k, u in unc.items():
            groups[u.group] += deriv[q][k] * u.true
            pct[u.group] = u.pct
            rand += abs(deriv[q][k]) * u.rand
        tol[q] = sum(pct[g] / 100.0 * abs(s) for g, s in groups.items()) + rand
    return f0, tol
