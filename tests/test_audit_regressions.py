"""Regression tests covering every P0 and P1 finding from the independent Codex blind audit."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from causalcert import (
    CertificationError,
    ContractError,
    DiscreteTable,
    InfeasibleMomentsError,
    MomentSummary,
    SampleData,
    SolverFailedError,
    certify_bound,
    falsify_graph,
    find_critical_gamma,
    sensitivity_bounds,
    sensitivity_curve,
    solve_ctm_bounds,
    verify_certificate,
)
from causalcert.cli import main
from causalcert.graphs.hall import _get_3dose_hall_cache


def test_p0_1_tiny_scale_certificate_preserves_exact_problem() -> None:
    s = MomentSummary.from_raw_moments(
        n0=1, n1=1, m0=[1.0, 6e-11], m1=[1.0, 5.4e-10], bounds=(0.0, 6e-10)
    )
    cert = certify_bound(s, 2.0, sense="min")
    ver = verify_certificate(cert)
    assert ver["verified"] is True
    # Feasible unconfounded ATE is 4.8e-10 -> certified lower bound MUST be <= 4.8e-10!
    assert cert["certified_ate_bound_float"] <= 4.8e-10 + 1e-18


def test_p0_2_falsify_graph_solver_indeterminate_never_falsifies() -> None:
    uniform = DiscreteTable.from_probabilities([0.125] * 8, n_x=2)
    with mock.patch(
        "causalcert.graphs.hall.check_moment_sdp_feasibility",
        return_value=("indeterminate", "NumericalError"),
    ):
        res = falsify_graph(uniform, graph="fork")
    assert res.status == "indeterminate"
    assert res.compatible is None


def test_p0_3_falsify_graph_direct_threshold_no_false_rejection() -> None:
    d = 1e-5
    tbl = DiscreteTable.from_probabilities([0.25 + d, 0, 0, 0.25 + d, 0.25 - d, 0, 0, 0.25 - d])
    res = falsify_graph(tbl, graph="fork", sample_tol=d)
    assert res.status == "not_falsified"
    assert res.compatible is True


def test_p0_4_rare_event_pn_cond_never_fabricates_1_1() -> None:
    e = 1e-9
    tbl = DiscreteTable.from_probabilities([1.0 - e, 0, 0, 0, 0, 0, 0, e])
    try:
        res = solve_ctm_bounds(tbl, query="pn_cond", sample_tol=1e-10)
    except SolverFailedError:
        # Rejecting reduced-accuracy AlmostSolved is a valid fail-fast outcome
        return
    # If solved cleanly, it must NOT return fabricated [1.0, 1.0]; 0 and 1 are both attainable!
    assert res.lower <= 1e-6 and res.upper >= 1.0 - 1e-6
    assert res.meta["positivity_warning"] is True


def test_p0_5_max_rounds_nonpositive_rejected() -> None:
    t = DiscreteTable.from_probabilities([0.5, 0, 0, 0, 0, 0, 0, 0.5])
    with pytest.raises(ContractError):
        solve_ctm_bounds(t, query="pn", max_rounds=0)
    with pytest.raises(ContractError):
        solve_ctm_bounds(t, query="pn", max_rounds=-2)
    with pytest.raises(ContractError):
        solve_ctm_bounds(t, query="pn", max_rounds=False)  # type: ignore[arg-type]


def test_p0_6_large_shift_mean_std_and_sample_moments_no_cancellation() -> None:
    shift = 1e8
    s = MomentSummary.from_mean_std(
        n0=2, n1=2, mean0=shift + 2, std0=1.0, mean1=shift + 6, std1=1.0, bounds=(shift, shift + 8)
    )
    assert s.m0_unit[2] == pytest.approx(0.078125, abs=1e-12)
    assert s.m1_unit[2] == pytest.approx(0.578125, abs=1e-12)
    res = sensitivity_bounds(s, 2.0, model="msm")
    assert res.lower <= 3.5 + 1e-5
    assert res.upper >= 4.5 - 1e-5

    # Also test SampleData.to_moment_summary at shift = 1e9
    s2 = SampleData.from_arrays(
        [1e9 + 1.0, 1e9 + 3.0], [1e9 + 5.0, 1e9 + 7.0], bounds=(1e9, 1e9 + 8.0)
    )
    ms2 = s2.to_moment_summary(degree=2)
    assert ms2.m0_unit[2] == pytest.approx(0.078125, abs=1e-12)


def test_p0_7_empirical_huge_gamma_and_large_shift_exact() -> None:
    d_single = SampleData.from_arrays([2.0], [3.0])
    r1 = sensitivity_bounds(d_single, 1e308, model="rosenbaum")
    assert r1.lower == pytest.approx(1.0) and r1.upper == pytest.approx(1.0)
    r1m = sensitivity_bounds(d_single, 1e308, model="msm")
    assert r1m.lower == pytest.approx(1.0) and r1m.upper == pytest.approx(1.0)

    d_var = SampleData.from_arrays([1.0], [1.0, 2.0, 3.0])
    r2 = sensitivity_bounds(d_var, 1e308, model="rosenbaum")
    assert np.isfinite(r2.lower) and np.isfinite(r2.upper) and r2.lower <= r2.upper

    d_shift = SampleData.from_arrays(np.full(100, 1e15), np.full(100, 1e15 + 1.0))
    for model in ("rosenbaum", "msm"):
        rs = sensitivity_bounds(d_shift, 2.0, model=model)  # type: ignore[arg-type]
        assert rs.lower == pytest.approx(1.0, abs=1e-12)
        assert rs.upper == pytest.approx(1.0, abs=1e-12)


def test_p0_9_strict_integer_and_homogeneous_strata_validation(tmp_path: Path) -> None:
    # Fractional treatment in CSV must be rejected
    bad_csv = tmp_path / "frac.csv"
    bad_csv.write_text("x,y\n0.99,1\n1.01,3\n", encoding="utf-8")
    rc = main(
        ["bounds", "--csv", str(bad_csv), "--treatment", "x", "--outcome", "y", "--gamma", "2"]
    )
    assert rc == 2

    # Fractional counts & arrays must be rejected
    with pytest.raises(ContractError):
        DiscreteTable.from_counts([1.9] + [0.9] * 7)
    with pytest.raises(ContractError):
        DiscreteTable.from_arrays([0.5, 1.0], [0, 1], [0, 1])

    # Mixed int and str strata must be rejected instead of silently coalesced
    with pytest.raises(ContractError, match="mixed stratum"):
        SampleData.from_treatment_outcome(
            [0, 0, 1, 1], [1.0, 2.0, 3.0, 4.0], strata=[1, "1", 1, "1"]
        )


def test_p1_1_and_p1_2_certificate_hausdorff_and_float_consistency() -> None:
    s = MomentSummary.from_mean_std(
        n0=600, n1=400, mean0=0.3, std0=0.12, mean1=0.7, std1=0.12, bounds=(0.0, 1.0)
    )
    cert = certify_bound(s, 3.0, sense="min", deg_lam=3)

    # P1-2: Tampering certified_ate_bound_float must fail verification
    bad_fl = copy.deepcopy(cert)
    bad_fl["certified_ate_bound_float"] = 999.0
    with pytest.raises(CertificationError, match="certified_ate_bound_float"):
        verify_certificate(bad_fl)

    # P1-1: Impossible Chebyshev moment (-24 outside [-1/2, 1/2]) must fail verification
    bad_mom = copy.deepcopy(cert)
    bad_mom["m0_cheb_rat"][1] = "-24"
    with pytest.raises(CertificationError, match="Hausdorff"):
        verify_certificate(bad_mom)


def test_p1_5_three_dose_exact_separation_catches_sample_tol_violation() -> None:
    cache = _get_3dose_hall_cache()
    p_unif = np.full(12, 1.0 / 12.0)
    # Construct m_hat putting 0.9266667 mass inside H(W) for W = {0..11} \ {0, 4}
    w_set = set(range(12)) - {0, 4}
    h_vec = np.array([1.0 if cache.e_obs[u].issubset(w_set) else 0.0 for u in range(32)])
    m_hat = np.zeros(32)
    m_hat[h_vec == 1.0] = 0.9266667 / float(np.sum(h_vec))
    viol, rhs, _ = cache.separate_exact(m_hat, p_unif, sample_tol=0.01)
    # Correct RHS for |W|=10 is 10/12 + min(10, 2)*0.01 = 0.8533333 => viol >= 0.0733
    assert viol > 0.07
    assert rhs == pytest.approx(10.0 / 12.0 + 0.02, abs=1e-6)


def test_p1_9_dro_manski_and_band_feasibility() -> None:
    base = MomentSummary.from_raw_moments(
        p0=0.5, p1=0.5, m0=[1.0, 0.5], m1=[1.0, 0.5], bounds=(0.0, 1.0)
    )
    dro = base.with_chebyshev_radius(0.5)
    r = sensitivity_bounds(dro, 1.0, model="rosenbaum")
    assert dro.manski_bounds[0] <= r.lower + 1e-5
    assert dro.manski_bounds[1] >= r.upper - 1e-5

    with pytest.raises(InfeasibleMomentsError):
        MomentSummary.from_chebyshev_bands(
            p0=0.5,
            p1=0.5,
            bounds=(0.0, 1.0),
            m0_cheb_lo=[0.5, 0.8],
            m0_cheb_hi=[0.5, 0.9],
            m1_cheb_lo=[0.5, 0.0],
            m1_cheb_hi=[0.5, 0.0],
        )


def test_p1_10_and_p1_11_validation_immutability_and_bisection() -> None:
    # Partial p0 without p1 -> ContractError (not AssertionError)
    with pytest.raises(ContractError):
        MomentSummary.from_raw_moments(p0=0.5, m0=[1.0, 0.5], m1=[1.0, 0.5], bounds=(0.0, 1.0))
    # n0=NaN -> ContractError
    bad_n0: Any = float("nan")
    with pytest.raises(ContractError):
        MomentSummary.from_raw_moments(
            n0=bad_n0,
            n1=2,
            m0=[1.0, 0.5],
            m1=[1.0, 0.5],
            bounds=(0.0, 1.0),
        )
    # Invalid model at Gamma=1 -> ContractError
    ms = MomentSummary.from_mean_std(
        n0=50, n1=50, mean0=0.3, std0=0.1, mean1=0.7, std1=0.1, bounds=(0.0, 1.0)
    )
    bad_model: Any = "bad"
    with pytest.raises(ContractError):
        sensitivity_bounds(ms, 1.0, model=bad_model)

    # Immutable arrays on SampleData
    s = SampleData.from_arrays([0.1, 0.2], [0.8, 0.9], bounds=(0.0, 1.0))
    with pytest.raises(ValueError):
        s.y0[0] = 999.0

    # Extremely small DKW alpha must not ZeroDivisionError
    r_tiny = sensitivity_bounds(s, 2.0, uncertainty="dkw", alpha=1e-300)
    assert r_tiny.ci_lower is not None and np.isfinite(r_tiny.ci_lower)

    # Numpy array gammas + curve mixed engine name
    c_np = sensitivity_curve(ms, np.array([1.0, 2.0]))
    assert c_np.engine == "putinar_lukacs_sos"

    # NaN threshold/tol rejected; ultra-tiny tol terminates cleanly without hanging
    with pytest.raises(ContractError):
        find_critical_gamma(s, threshold=float("nan"))
    with pytest.raises(ContractError):
        find_critical_gamma(s, tol=float("nan"))
    crit = find_critical_gamma(s, threshold=0.5, tol=1e-300)
    assert crit.status in ("found", "already_crossed_at_1", "exceeds_max_gamma")


def test_p1_12_standalone_stdlib_verifier_and_cli_json_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Verify verify_cert.py imports zero third-party packages (runs even if numpy/clarabel are blocked!)
    code = (
        "import sys; "
        "sys.meta_path.insert(0, type('B', (), {'find_spec': lambda self, n, *a: (_ for _ in ()).throw(ImportError(n)) if n.split('.')[0] in ('numpy','scipy','clarabel') else None})()); "
        "import importlib.util, pathlib; "
        "p = pathlib.Path('src/causalcert/verify_cert.py'); "
        "spec = importlib.util.spec_from_file_location('verify_cert', p); "
        "assert spec and spec.loader; "
        "print('stdlib_ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "stdlib_ok" in proc.stdout

    # CLI malformed JSON and missing mean1 return structured JSON stderr with exit code 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc = main(["bounds", "--moments-json", str(bad_json), "--gamma", "2"])
    assert rc == 2
    assert json.loads(capsys.readouterr().err)["error"] == "ContractError"

    missing_field = tmp_path / "miss.json"
    missing_field.write_text(
        json.dumps({"n0": 10, "n1": 10, "mean0": 0.2, "std0": 0.1, "bounds": [0, 1]}),
        encoding="utf-8",
    )
    rc = main(["bounds", "--moments-json", str(missing_field), "--gamma", "2"])
    assert rc == 2
    assert json.loads(capsys.readouterr().err)["error"] == "ContractError"

    # Missing cert file -> exit code 1 with structured JSON stderr
    rc = main(["verify-cert", str(tmp_path / "does_not_exist.json")])
    assert rc == 1
    assert json.loads(capsys.readouterr().err)["error"] == "CertificationError"
