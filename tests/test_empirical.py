"""Falsification tests for the exact O(n log n) empirical CVaR engine."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from causalcert import (
    SampleData,
    find_critical_gamma,
    sensitivity_bounds,
    sensitivity_curve,
)
from causalcert.domain import SensitivityModel


def _brute_lp_rosenbaum(y0: np.ndarray, y1: np.ndarray, gamma: float) -> tuple[float, float]:
    n0, n1 = len(y0), len(y1)
    p0, p1 = n0 / (n0 + n1), n1 / (n0 + n1)
    lam_lo, lam_hi = p1 / (gamma * p0), p1 / p0
    lams = np.linspace(lam_lo, lam_hi, 151)
    y0_bar, y1_bar = float(np.mean(y0)), float(np.mean(y1))
    best_lo, best_hi = 1e9, -1e9
    for lam in lams:
        b1 = [(p1 / (n1 * gamma * lam), p1 / (n1 * lam))] * n1
        b0 = [(lam * p0 / n0, gamma * lam * p0 / n0)] * n0
        r1_hi = linprog(-y1, A_eq=np.ones((1, n1)), b_eq=[p0], bounds=b1, method="highs")
        r0_lo = linprog(y0, A_eq=np.ones((1, n0)), b_eq=[p1], bounds=b0, method="highs")
        r1_lo = linprog(y1, A_eq=np.ones((1, n1)), b_eq=[p0], bounds=b1, method="highs")
        r0_hi = linprog(-y0, A_eq=np.ones((1, n0)), b_eq=[p1], bounds=b0, method="highs")
        hi = (p1 * y1_bar - r1_hi.fun) - (p0 * y0_bar + r0_lo.fun)
        lo = (p1 * y1_bar + r1_lo.fun) - (p0 * y0_bar - r0_hi.fun)
        best_hi = max(best_hi, float(hi))
        best_lo = min(best_lo, float(lo))
    return best_lo, best_hi


@pytest.mark.parametrize("gamma", [1.0, 1.5, 3.0, 8.0])
def test_exact_rosenbaum_matches_or_beats_lp_grid(gamma: float) -> None:
    rng = np.random.default_rng(123)
    y0 = rng.normal(-2.0, 1.5, size=25)
    y1 = rng.normal(1.5, 2.0, size=18)
    data = SampleData.from_arrays(y0, y1)
    res = sensitivity_bounds(data, gamma, model="rosenbaum")
    if gamma == 1.0:
        assert res.lower == pytest.approx(data.naive_ate)
        assert res.upper == pytest.approx(data.naive_ate)
        return
    lp_lo, lp_hi = _brute_lp_rosenbaum(y0, y1, gamma)
    # Exact engine is the true global optimum over all lambda in [L, U], so it must be at least as extreme as any grid
    assert res.lower <= lp_lo + 1e-10
    assert res.upper >= lp_hi - 1e-10
    # And close to the fine 151-point LP grid
    assert abs(res.lower - lp_lo) < 5e-3
    assert abs(res.upper - lp_hi) < 5e-3


def test_rosenbaum_msm_inclusion_chain() -> None:
    """For every Gamma >= 1: Rosenbaum(Gamma) subseteq MSM(Gamma) subseteq Rosenbaum(Gamma^2)."""
    rng = np.random.default_rng(7)
    data = SampleData.from_arrays(rng.exponential(2.0, size=200), rng.exponential(5.0, size=150))
    for g in (1.2, 2.0, 3.5):
        r_g = sensitivity_bounds(data, g, model="rosenbaum")
        m_g = sensitivity_bounds(data, g, model="msm")
        r_g2 = sensitivity_bounds(data, g * g, model="rosenbaum")
        assert r_g2.lower <= m_g.lower + 1e-12
        assert m_g.lower <= r_g.lower + 1e-12
        assert r_g.upper <= m_g.upper + 1e-12
        assert m_g.upper <= r_g2.upper + 1e-12


def test_affine_invariance_unbounded_outcomes() -> None:
    rng = np.random.default_rng(99)
    y0 = rng.normal(0.0, 1.0, size=120)
    y1 = rng.normal(1.2, 1.3, size=80)
    scale, shift = 2500.0, -100_000.0
    d1 = SampleData.from_arrays(y0, y1)
    d2 = SampleData.from_arrays(scale * y0 + shift, scale * y1 + shift)
    models: tuple[SensitivityModel, ...] = ("rosenbaum", "msm")
    for model in models:
        r1 = sensitivity_bounds(d1, 2.5, model=model)
        r2 = sensitivity_bounds(d2, 2.5, model=model)
        assert r2.lower == pytest.approx(scale * r1.lower, rel=1e-10)
        assert r2.upper == pytest.approx(scale * r1.upper, rel=1e-10)


def test_degenerate_constant_and_extreme_imbalance() -> None:
    d_const = SampleData.from_arrays(np.full(50, 3.0), np.full(50, 7.0))
    r_c = sensitivity_bounds(d_const, 5.0)
    assert r_c.lower == pytest.approx(4.0)
    assert r_c.upper == pytest.approx(4.0)

    rng = np.random.default_rng(11)
    d_imb = SampleData.from_arrays(rng.uniform(0, 1, size=990), rng.uniform(0.5, 1.5, size=10))
    r_i = sensitivity_bounds(d_imb, 3.0)
    assert r_i.lower < d_imb.naive_ate < r_i.upper


def test_stratified_aggregation_exact() -> None:
    rng = np.random.default_rng(5)
    y0_a, y1_a = rng.normal(0.0, 1.0, 60), rng.normal(1.0, 1.0, 40)
    y0_b, y1_b = rng.normal(5.0, 1.0, 30), rng.normal(7.0, 1.0, 70)
    d_all = SampleData.from_arrays(
        np.concatenate([y0_a, y0_b]),
        np.concatenate([y1_a, y1_b]),
        strata0=["A"] * 60 + ["B"] * 30,
        strata1=["A"] * 40 + ["B"] * 70,
    )
    r_all = sensitivity_bounds(d_all, 2.0)
    r_a = sensitivity_bounds(SampleData.from_arrays(y0_a, y1_a), 2.0)
    r_b = sensitivity_bounds(SampleData.from_arrays(y0_b, y1_b), 2.0)
    assert r_all.lower == pytest.approx(0.5 * r_a.lower + 0.5 * r_b.lower, abs=1e-12)
    assert r_all.upper == pytest.approx(0.5 * r_a.upper + 0.5 * r_b.upper, abs=1e-12)


def test_dkw_and_bootstrap_uncertainty_modes() -> None:
    rng = np.random.default_rng(31)
    data = SampleData.from_arrays(
        rng.beta(2, 5, size=300), rng.beta(5, 2, size=200), bounds=(0.0, 1.0)
    )
    r_dkw = sensitivity_bounds(data, 2.0, uncertainty="dkw", alpha=0.05)
    assert r_dkw.ci_lower is not None and r_dkw.ci_upper is not None
    # DKW band is strictly conservative around the empirical identification interval
    assert r_dkw.ci_lower <= r_dkw.lower + 1e-12
    assert r_dkw.ci_upper >= r_dkw.upper - 1e-12
    # And stays within Manski bounds at Gamma -> inf; finite-sample DKW stays within [-1, 1]
    assert -1.0 - 1e-12 <= r_dkw.ci_lower <= r_dkw.ci_upper <= 1.0 + 1e-12

    r_boot1 = sensitivity_bounds(
        data, 2.0, uncertainty="bootstrap", alpha=0.05, n_bootstrap=100, seed=42
    )
    r_boot2 = sensitivity_bounds(
        data, 2.0, uncertainty="bootstrap", alpha=0.05, n_bootstrap=100, seed=42
    )
    assert r_boot1.ci_lower == r_boot2.ci_lower
    assert r_boot1.ci_upper == r_boot2.ci_upper
    assert r_boot1.ci_lower is not None and r_boot1.ci_upper is not None
    assert r_boot1.ci_lower < r_boot1.lower < r_boot1.upper < r_boot1.ci_upper


def test_critical_gamma_bisection_and_curve() -> None:
    rng = np.random.default_rng(17)
    data = SampleData.from_arrays(rng.normal(0.0, 1.0, size=500), rng.normal(0.6, 1.0, size=500))
    crit = find_critical_gamma(data, threshold=0.0, direction="positive", tol=1e-4)
    assert crit.status == "found" and crit.gamma_critical is not None
    g_star = crit.gamma_critical
    assert sensitivity_bounds(data, max(1.0, g_star - 5e-4)).lower > 0.0
    assert sensitivity_bounds(data, g_star + 5e-4).lower <= 0.0

    # Negative direction already crossed at Gamma=1 when naive ATE > 0
    crit_neg = find_critical_gamma(data, threshold=0.0, direction="negative")
    assert crit_neg.status == "already_crossed_at_1"
    assert crit_neg.gamma_critical == 1.0

    # Curve monotonicity in width
    curve = sensitivity_curve(data, [1.0, 1.5, 2.5, 4.0])
    widths = [r.width for r in curve.results]
    assert widths == sorted(widths)
