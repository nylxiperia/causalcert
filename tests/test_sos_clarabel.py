"""Falsification tests for the native Clarabel Putinar-Lukacs SOS engine."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from causalcert import MomentSummary, SampleData, find_critical_gamma, sensitivity_bounds
from causalcert.domain import SensitivityModel


def _beta_raw_moments(a: int, b: int, deg: int) -> list[float]:
    ms = [Fraction(1)]
    for r in range(1, deg + 1):
        ms.append(ms[-1] * Fraction(a + r - 1, a + b + r - 1))
    return [float(x) for x in ms]


# Reference values from Causal-POP-SOS Exp 9 CVXPY+Clarabel benchmark (Beta(2,5) vs Beta(5,2), p0=0.6, p1=0.4)
EXP9_REF_D4 = {
    1.25: (0.41153595339932875, 0.4449542347868664),
    1.50: (0.3971839192808553, 0.45785766287800655),
    2.00: (0.3749508641190063, 0.4773683959950616),
    3.00: (0.3438838261189851, 0.5032384900544082),
    5.00: (0.30451385754768207, 0.533498265692114),
    8.00: (0.2675054504942999, 0.5594983485340631),
    12.0: (0.23528507899604964, 0.5808541666768565),
}

EXP9_REF_G3_BY_DEG = {
    1: (0.20742115027134628, 0.5526613024385075),
    2: (0.33958127153439543, 0.5175615898571594),
    4: (0.3438838261189851, 0.5032384900544082),
    6: (0.34939233110062495, 0.5015766439064017),
}


@pytest.mark.parametrize("gamma,expected", list(EXP9_REF_D4.items()))
def test_native_clarabel_reconciles_exp9_oracle(
    gamma: float, expected: tuple[float, float]
) -> None:
    summary = MomentSummary.from_raw_moments(
        p0=0.6,
        p1=0.4,
        m0=_beta_raw_moments(2, 5, 4),
        m1=_beta_raw_moments(5, 2, 4),
        bounds=(0.0, 1.0),
    )
    res = sensitivity_bounds(summary, gamma, model="rosenbaum", deg_lam=4)
    assert res.lower == pytest.approx(expected[0], abs=1e-6)
    assert res.upper == pytest.approx(expected[1], abs=1e-6)


def test_strict_moment_nesting_down_to_empirical_cvar() -> None:
    """Manski supseteq SOS(d=1) supseteq SOS(d=2) supseteq SOS(d=4) supseteq SOS(d=6) supseteq Exact CVaR."""
    rng = np.random.default_rng(2026)
    sample = SampleData.from_arrays(
        rng.beta(2, 5, size=1200), rng.beta(5, 2, size=800), bounds=(0.0, 1.0)
    )
    exact = sensitivity_bounds(sample, 3.0)
    mb = sample.manski_bounds
    assert mb is not None
    prev_lo, prev_hi = mb
    for deg in (1, 2, 4, 6):
        ms = sample.to_moment_summary(degree=deg)
        res = sensitivity_bounds(ms, 3.0, deg_lam=4)
        assert res.lower >= prev_lo - 1e-5
        assert res.upper <= prev_hi + 1e-5
        assert res.lower <= exact.lower + 1e-5
        assert res.upper >= exact.upper - 1e-5
        prev_lo, prev_hi = res.lower, res.upper


@pytest.mark.parametrize("deg,expected", list(EXP9_REF_G3_BY_DEG.items()))
def test_moment_order_sweep_matches_oracle(deg: int, expected: tuple[float, float]) -> None:
    summary = MomentSummary.from_raw_moments(
        p0=0.6,
        p1=0.4,
        m0=_beta_raw_moments(2, 5, deg),
        m1=_beta_raw_moments(5, 2, deg),
        bounds=(0.0, 1.0),
    )
    res = sensitivity_bounds(summary, 3.0, deg_lam=4)
    assert res.lower == pytest.approx(expected[0], abs=1e-6)
    assert res.upper == pytest.approx(expected[1], abs=1e-6)


def test_affine_invariance_sos_arbitrary_bounds() -> None:
    lo_b, hi_b = -50.0, 150.0
    span = hi_b - lo_b
    u0 = _beta_raw_moments(2, 5, 2)
    u1 = _beta_raw_moments(5, 2, 2)
    s_unit = MomentSummary.from_raw_moments(p0=0.6, p1=0.4, m0=u0, m1=u1, bounds=(0.0, 1.0))

    mean0 = lo_b + span * u0[1]
    var0 = (span**2) * (u0[2] - u0[1] ** 2)
    mean1 = lo_b + span * u1[1]
    var1 = (span**2) * (u1[2] - u1[1] ** 2)
    s_scaled = MomentSummary.from_mean_std(
        p0=0.6,
        p1=0.4,
        mean0=mean0,
        std0=var0**0.5,
        mean1=mean1,
        std1=var1**0.5,
        bounds=(lo_b, hi_b),
    )
    models: tuple[SensitivityModel, ...] = ("rosenbaum", "msm")
    for model in models:
        r_u = sensitivity_bounds(s_unit, 3.0, model=model)
        r_s = sensitivity_bounds(s_scaled, 3.0, model=model)
        assert r_s.lower == pytest.approx(span * r_u.lower, rel=1e-6)
        assert r_s.upper == pytest.approx(span * r_u.upper, rel=1e-6)


def test_moment_dro_monotonic_and_sound_against_corners() -> None:
    base = MomentSummary.from_raw_moments(
        p0=0.6,
        p1=0.4,
        m0=_beta_raw_moments(2, 5, 2),
        m1=_beta_raw_moments(5, 2, 2),
        bounds=(0.0, 1.0),
    )
    models: tuple[SensitivityModel, ...] = ("rosenbaum", "msm")
    for model in models:
        r0 = sensitivity_bounds(base, 3.0, model=model)
        r_eps = sensitivity_bounds(base.with_chebyshev_radius(0.01), 3.0, model=model)
        r_eps2 = sensitivity_bounds(base.with_chebyshev_radius(0.02), 3.0, model=model)
        assert r_eps2.lower < r_eps.lower < r0.lower
        assert r0.upper < r_eps.upper < r_eps2.upper

        # Corner perturbations inside +/- 0.01 Chebyshev box must lie inside r_eps
        for s01 in (-1.0, 1.0):
            for s11 in (-1.0, 1.0):
                m0_c = base.m0_cheb + np.array([0.0, s01 * 0.01, 0.0])
                m1_c = base.m1_cheb + np.array([0.0, s11 * 0.01, 0.0])
                pt = MomentSummary.from_chebyshev_bands(
                    p0=0.6,
                    p1=0.4,
                    bounds=(0.0, 1.0),
                    m0_cheb_lo=m0_c,
                    m0_cheb_hi=m0_c,
                    m1_cheb_lo=m1_c,
                    m1_cheb_hi=m1_c,
                )
                r_pt = sensitivity_bounds(pt, 3.0, model=model)
                assert r_eps.lower <= r_pt.lower + 1e-6
                assert r_eps.upper >= r_pt.upper - 1e-6


def test_sos_msm_rosenbaum_inclusion_and_critical_gamma() -> None:
    s = MomentSummary.from_mean_std(
        n0=600, n1=400, mean0=0.35, std0=0.15, mean1=0.65, std1=0.15, bounds=(0.0, 1.0)
    )
    r_g = sensitivity_bounds(s, 2.0, model="rosenbaum")
    m_g = sensitivity_bounds(s, 2.0, model="msm")
    r_g2 = sensitivity_bounds(s, 4.0, model="rosenbaum")
    assert r_g2.lower <= m_g.lower + 1e-5
    assert m_g.lower <= r_g.lower + 1e-5
    assert r_g.upper <= m_g.upper + 1e-5
    assert m_g.upper <= r_g2.upper + 1e-5

    crit = find_critical_gamma(s, threshold=0.0, direction="positive", model="msm", tol=1e-3)
    assert crit.status == "found" and crit.gamma_critical is not None
    assert sensitivity_bounds(s, crit.gamma_critical - 2e-3, model="msm").lower > 0.0
    assert sensitivity_bounds(s, crit.gamma_critical + 2e-3, model="msm").lower <= 0.0
