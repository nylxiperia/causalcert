"""Tests for optional Matplotlib sensitivity curve visualization helper."""

from __future__ import annotations

import pytest

from causalcert import (
    ContractError,
    MomentSummary,
    SampleData,
    SensitivityCurve,
    find_critical_gamma,
    plot_sensitivity_curve,
    sensitivity_curve,
)


def test_plot_sensitivity_curve_empirical_and_moments() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rng = np.random.default_rng(7)
    sample = SampleData.from_arrays(rng.normal(0.0, 1.0, 120), rng.normal(0.8, 1.0, 120))
    curve = sensitivity_curve(
        sample, [1.0, 1.5, 2.0, 3.0], uncertainty="bootstrap", n_bootstrap=40, seed=0
    )
    crit = find_critical_gamma(sample, threshold=0.0, direction="positive")

    fig, ax = plot_sensitivity_curve(curve, critical_gamma=crit, title="Test Empirical")
    assert ax.get_title() == "Test Empirical"
    plt.close(fig)

    summary = MomentSummary.from_mean_std(
        n0=600, n1=400, mean0=0.3, std0=0.12, mean1=0.7, std1=0.12, bounds=(0.0, 1.0)
    )
    m_curve = sensitivity_curve(summary, [1.0, 2.0, 3.0])
    fig2, ax2 = plot_sensitivity_curve(m_curve, show_manski=True, critical_gamma=2.5)
    assert len(ax2.lines) >= 3
    plt.close(fig2)


def test_plot_rejects_invalid_curve() -> None:
    empty = SensitivityCurve(model="rosenbaum", engine="exact_empirical_cvar", results=())
    with pytest.raises(ContractError):
        plot_sensitivity_curve(empty)
