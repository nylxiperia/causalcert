"""End-to-end JSON CLI contract tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from causalcert.cli import main


def test_cli_csv_bounds_curve_and_critical_gamma(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "trial.csv"
    # Overlapping arms so breakdown Gamma* is finite
    rows = (
        ["x,y"]
        + [f"0,{0.1 + 0.02 * i}" for i in range(40)]
        + [f"1,{0.3 + 0.02 * i}" for i in range(40)]
    )
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    rc = main(
        ["bounds", "--csv", str(csv_path), "--treatment", "x", "--outcome", "y", "--gamma", "2.0"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["engine"] == "exact_empirical_cvar"
    assert out["lower"] > 0.0

    rc = main(
        ["curve", "--csv", str(csv_path), "--treatment", "x", "--outcome", "y", "--gammas", "1,2,3"]
    )
    assert rc == 0
    out_c = json.loads(capsys.readouterr().out)
    assert len(out_c["results"]) == 3

    rc = main(["critical-gamma", "--csv", str(csv_path), "--treatment", "x", "--outcome", "y"])
    assert rc == 0
    out_g = json.loads(capsys.readouterr().out)
    assert out_g["status"] == "found" and out_g["gamma_critical"] > 1.0

    # Disjoint supports (min y1 > max y0): ATE > 0 for every finite Gamma -> exceeds_max_gamma
    disjoint_csv = tmp_path / "disjoint.csv"
    d_rows = (
        ["x,y"]
        + [f"0,{0.2 + 0.01 * i}" for i in range(40)]
        + [f"1,{0.6 + 0.01 * i}" for i in range(40)]
    )
    disjoint_csv.write_text("\n".join(d_rows), encoding="utf-8")
    rc = main(["critical-gamma", "--csv", str(disjoint_csv), "--treatment", "x", "--outcome", "y"])
    assert rc == 0
    out_d = json.loads(capsys.readouterr().out)
    assert out_d["status"] == "exceeds_max_gamma" and out_d["gamma_critical"] is None


def test_cli_moments_certify_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mom_path = tmp_path / "summary.json"
    mom_path.write_text(
        json.dumps(
            {
                "n0": 600,
                "n1": 400,
                "mean0": 0.3,
                "std0": 0.12,
                "mean1": 0.7,
                "std1": 0.12,
                "bounds": [0.0, 1.0],
            }
        ),
        encoding="utf-8",
    )
    cert_path = tmp_path / "cert.json"

    rc = main(
        [
            "certify",
            "--moments-json",
            str(mom_path),
            "--gamma",
            "3.0",
            "--sense",
            "min",
            "--out",
            str(cert_path),
        ]
    )
    assert rc == 0
    out_gen = json.loads(capsys.readouterr().out)
    assert out_gen["ok"] is True
    assert cert_path.is_file()

    rc = main(["verify-cert", str(cert_path)])
    assert rc == 0
    out_ver = json.loads(capsys.readouterr().out)
    assert out_ver["verified"] is True

    # Tamper and expect exit code 1
    bad_cert = json.loads(cert_path.read_text(encoding="utf-8"))
    bad_cert["certified_ate_bound_rat"] = "9/10"
    cert_path.write_text(json.dumps(bad_cert), encoding="utf-8")
    rc = main(["verify-cert", str(cert_path)])
    assert rc == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "CertificationError"


def test_cli_contract_error_exit_code_2(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["bounds", "--gamma", "2.0"])
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "ContractError"
