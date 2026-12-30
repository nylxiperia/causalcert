"""Contract and invariant tests for domain value objects and moment validation."""

from __future__ import annotations

import numpy as np
import pytest

from causalcert import (
    ContractError,
    InfeasibleMomentsError,
    MomentSummary,
    SampleData,
    sensitivity_bounds,
)


def test_sample_data_contract_rejections() -> None:
    with pytest.raises(ContractError):
        SampleData.from_arrays([], [1.0, 2.0])
    with pytest.raises(ContractError):
        SampleData.from_arrays([1.0, np.nan], [2.0, 3.0])
    with pytest.raises(ContractError):
        SampleData.from_arrays([1.0, np.inf], [2.0, 3.0])
    with pytest.raises(ContractError):
        SampleData.from_arrays([[1.0, 2.0]], [1.0])
    with pytest.raises(ContractError):
        SampleData.from_arrays([0.1, 0.9], [0.2, 1.1], bounds=(0.0, 1.0))
    with pytest.raises(ContractError):
        SampleData.from_arrays([0.1, 0.5], [0.2, 0.8], bounds=(1.0, 1.0))
    with pytest.raises(ContractError):
        SampleData.from_treatment_outcome([0, 1, 2], [1.0, 2.0, 3.0])
    with pytest.raises(ContractError):
        SampleData.from_treatment_outcome([0, 0, 0], [1.0, 2.0, 3.0])


def test_strata_positivity_contract() -> None:
    with pytest.raises(ContractError, match="Positivity violation"):
        SampleData.from_arrays(
            [1.0, 2.0],
            [3.0, 4.0],
            strata0=["A", "B"],
            strata1=["A", "A"],
        )


def test_from_dataframe_duck_typed() -> None:
    class _Col:
        def __init__(self, vals: list[float]) -> None:
            self._vals = vals

        def to_numpy(self) -> np.ndarray:
            return np.asarray(self._vals)

    fake_df = {
        "t": _Col([0, 0, 1, 1]),
        "y": _Col([1.0, 2.0, 4.0, 5.0]),
        "s": _Col([0, 1, 0, 1]),
    }
    s = SampleData.from_dataframe(fake_df, treatment="t", outcome="y", strata="s")
    assert s.n0 == 2 and s.n1 == 2
    assert s.naive_ate == pytest.approx(3.0)


def test_hausdorff_moment_rejection() -> None:
    # m2 > m1 is impossible on [0, 1] since y^2 <= y
    with pytest.raises(InfeasibleMomentsError):
        MomentSummary.from_raw_moments(
            p0=0.5, p1=0.5, m0=[1.0, 0.4, 0.5], m1=[1.0, 0.6, 0.4], bounds=(0.0, 1.0)
        )
    # Negative variance: m2 < m1^2
    with pytest.raises(InfeasibleMomentsError):
        MomentSummary.from_raw_moments(
            p0=0.5, p1=0.5, m0=[1.0, 0.5, 0.2], m1=[1.0, 0.5, 0.3], bounds=(0.0, 1.0)
        )
    # Odd degree impossible: m3 > m2 on [0, 1]
    with pytest.raises(InfeasibleMomentsError):
        MomentSummary.from_raw_moments(
            p0=0.5, p1=0.5, m0=[1.0, 0.5, 0.3, 0.35], m1=[1.0, 0.5, 0.3, 0.2], bounds=(0.0, 1.0)
        )
    # Mean outside declared bounds
    with pytest.raises(InfeasibleMomentsError):
        MomentSummary.from_mean_std(
            n0=100, n1=100, mean0=1.2, std0=0.1, mean1=0.5, std1=0.1, bounds=(0.0, 1.0)
        )


def test_gamma_and_uncertainty_contract_rejections() -> None:
    s = SampleData.from_arrays([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    with pytest.raises(ContractError):
        sensitivity_bounds(s, gamma=0.99)
    with pytest.raises(ContractError):
        sensitivity_bounds(s, gamma=float("inf"))
    with pytest.raises(ContractError):
        sensitivity_bounds(s, gamma=True)  # type: ignore[arg-type]
    # DKW without bounds must fail loudly
    with pytest.raises(ContractError, match="bounds"):
        sensitivity_bounds(s, gamma=2.0, uncertainty="dkw")

    ms = MomentSummary.from_mean_std(
        n0=60, n1=40, mean0=0.3, std0=0.1, mean1=0.7, std1=0.1, bounds=(0.0, 1.0)
    )
    with pytest.raises(ContractError, match="Moment-DRO"):
        sensitivity_bounds(ms, gamma=2.0, uncertainty="bootstrap")
