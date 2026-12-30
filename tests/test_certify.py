"""Falsification & adversarial tampering tests for zero-float rational Bareiss certificates."""

from __future__ import annotations

import copy
from fractions import Fraction
from pathlib import Path

import pytest

from causalcert import (
    CertificationError,
    MomentSummary,
    certify_bound,
    sensitivity_bounds,
    verify_certificate,
    verify_certificate_file,
)
from causalcert.domain import BoundSense


def _beta_raw_moments(a: int, b: int, deg: int) -> list[float]:
    ms = [Fraction(1)]
    for r in range(1, deg + 1):
        ms.append(ms[-1] * Fraction(a + r - 1, a + b + r - 1))
    return [float(x) for x in ms]


@pytest.mark.parametrize("deg", [2, 4])
@pytest.mark.parametrize("sense", ["min", "max"])
def test_certify_and_verify_both_senses_and_degrees(deg: int, sense: BoundSense) -> None:
    summary = MomentSummary.from_raw_moments(
        p0=0.6,
        p1=0.4,
        m0=_beta_raw_moments(2, 5, deg),
        m1=_beta_raw_moments(5, 2, deg),
        bounds=(0.0, 1.0),
    )
    num = sensitivity_bounds(summary, 3.0, deg_lam=3)
    cert = certify_bound(summary, 3.0, sense=sense, deg_lam=3)
    ver = verify_certificate(cert)
    assert ver["verified"] is True
    assert ver["bareiss_pivots"] == ver["expected_pivots"]

    val = cert["certified_ate_bound_float"]
    if sense == "min":
        assert val <= num.lower + 1e-6
        assert abs(num.lower - val) < 5e-3
    else:
        assert val >= num.upper - 1e-6
        assert abs(val - num.upper) < 5e-3


def test_certify_non_unit_affine_bounds() -> None:
    summary = MomentSummary.from_mean_std(
        n0=600,
        n1=400,
        mean0=20.0,
        std0=12.0,
        mean1=55.0,
        std1=12.0,
        bounds=(-20.0, 80.0),
    )
    cert = certify_bound(summary, 2.5, sense="min", deg_lam=3)
    ver = verify_certificate(cert)
    assert ver["verified"] is True
    assert cert["certified_ate_bound_float"] > 0.0


def test_adversarial_tampering_always_rejected(tmp_path: Path) -> None:
    summary = MomentSummary.from_mean_std(
        n0=600, n1=400, mean0=0.3, std0=0.12, mean1=0.7, std1=0.12, bounds=(0.0, 1.0)
    )
    cert = certify_bound(summary, 3.0, sense="min", deg_lam=3)

    # 1. Inflate claimed ATE lower bound
    bad1 = copy.deepcopy(cert)
    bad1["certified_unit_bound_rat"] = "1/1"
    bad1["certified_ate_bound_rat"] = "1/1"
    with pytest.raises(CertificationError):
        verify_certificate(bad1)

    # 2. Corrupt a single G0_upper entry
    bad2 = copy.deepcopy(cert)
    orig = Fraction(bad2["residuals_2d"][0]["G0_upper"][0][0])
    bad2["residuals_2d"][0]["G0_upper"][0][0] = str(orig + Fraction(1, 1000))
    with pytest.raises(CertificationError):
        verify_certificate(bad2)

    # 3. Inject negative PSD factor weight
    bad3 = copy.deepcopy(cert)
    bad3["top_1d"]["Gb_factors"] = [["-1/100", ["1", "0"]]]
    with pytest.raises(CertificationError):
        verify_certificate(bad3)

    # 4. Break affine scaling consistency
    bad4 = copy.deepcopy(cert)
    bad4["certified_ate_bound_rat"] = "999/1000"
    with pytest.raises(CertificationError):
        verify_certificate(bad4)

    # 5. Duplicate JSON key in file must be rejected
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        '{"certificate_type": "continuous_rosenbaum_chebyshev_sos_v1", "certificate_type": "x"}',
        encoding="utf-8",
    )
    with pytest.raises(CertificationError, match="Duplicate JSON key"):
        verify_certificate_file(dup_file)
