"""Falsification & reconciliation tests for Module B (non-LP causal graphs, Hall/Epigraph, falsification)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from causalcert import (
    ContractError,
    DiscreteTable,
    falsify_graph,
    solve_ctm_bounds,
)
from causalcert.cli import main


def _sample_realizable_ctm_table(rng: np.random.Generator, n_x: int = 2) -> DiscreteTable:
    """Draw a genuinely realizable observational distribution from a random CTM SCM."""
    from itertools import product

    rm_list = list(product([0, 1], repeat=n_x))
    ry_list = list(product([0, 1], repeat=2))
    n_a, n_b = len(rm_list), len(ry_list)
    alpha = rng.dirichlet(np.full(n_a, 0.25))
    beta = rng.dirichlet(np.full(n_b, 0.25))
    m_mat = np.outer(alpha, beta)
    px = rng.dirichlet(np.full(n_x, 0.35), size=(n_a, n_b))

    probs = np.zeros(4 * n_x, dtype=np.float64)
    for i, rm in enumerate(rm_list):
        for j, ry in enumerate(ry_list):
            for x in range(n_x):
                m_val = rm[x]
                y_val = ry[m_val]
                probs[x * 4 + m_val * 2 + y_val] += float(m_mat[i, j] * px[i, j, x])
    return DiscreteTable.from_probabilities(probs, n_x=n_x)


def _true_ctm_ate_and_pn(rng: np.random.Generator) -> tuple[DiscreteTable, float, float]:
    """Generate a realizable binary CTM distribution together with its ground-truth ATE and PN numerator."""
    from itertools import product

    rm_list = list(product([0, 1], repeat=2))
    ry_list = list(product([0, 1], repeat=2))
    alpha = rng.dirichlet(np.full(4, 0.25))
    beta = rng.dirichlet(np.full(4, 0.25))
    m_mat = np.outer(alpha, beta)
    px1 = rng.uniform(0.0, 1.0, size=(4, 4))

    probs = np.zeros(8, dtype=np.float64)
    ate = 0.0
    pn_num = 0.0
    for i, rm in enumerate(rm_list):
        for j, ry in enumerate(ry_list):
            m_ij = float(m_mat[i, j])
            ate += m_ij * float(ry[rm[1]] - ry[rm[0]])
            p1 = float(px1[i, j])
            if ry[rm[1]] == 1 and ry[rm[0]] == 0:
                pn_num += m_ij * p1
            probs[0 * 4 + rm[0] * 2 + ry[rm[0]]] += m_ij * (1.0 - p1)
            probs[1 * 4 + rm[1] * 2 + ry[rm[1]]] += m_ij * p1
    return DiscreteTable.from_probabilities(probs, n_x=2), ate, pn_num


def test_discrete_table_contracts() -> None:
    with pytest.raises(ContractError):
        DiscreteTable.from_probabilities([0.5, 0.5], n_x=2)
    with pytest.raises(ContractError):
        DiscreteTable.from_probabilities([0.2] * 8, n_x=2)
    with pytest.raises(ContractError):
        DiscreteTable.from_counts([0] * 8, n_x=2)
    with pytest.raises(ContractError):
        DiscreteTable.from_arrays([0, 1], [0, 2], [0, 1])

    t = DiscreteTable.from_arrays([0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0])
    assert t.n_x == 2 and t.n_samples == 4
    assert t.hoeffding_radius(0.05) > 0.0


def test_binary_ctm_hall_l2_contains_ground_truth_and_crushes_lp_ghost() -> None:
    rng = np.random.default_rng(123)
    total_lp_w = 0.0
    total_hall_w = 0.0
    for _ in range(2):
        tbl, true_ate, true_pn = _true_ctm_ate_and_pn(rng)
        r_ate = solve_ctm_bounds(tbl, query="ate")
        assert r_ate.lp_lower - 1e-6 <= r_ate.lower <= true_ate + 1e-5
        assert true_ate - 1e-5 <= r_ate.upper <= r_ate.lp_upper + 1e-6
        total_lp_w += r_ate.lp_width
        total_hall_w += r_ate.width

        r_pn = solve_ctm_bounds(tbl, query="pn")
        assert r_pn.lp_lower - 1e-6 <= r_pn.lower <= true_pn + 1e-5
        assert true_pn - 1e-5 <= r_pn.upper <= r_pn.lp_upper + 1e-6

    # Hall-L2 must strictly tighten the LP causal ghost across non-trivial tables
    assert total_hall_w < total_lp_w


def test_binary_ctm_finite_sample_tolerance_widens_cleanly() -> None:
    rng = np.random.default_rng(7)
    tbl, true_ate, _ = _true_ctm_ate_and_pn(rng)
    # Draw finite sample of n = 2000 from tbl
    counts = rng.multinomial(2000, tbl.probs)
    emp_tbl = DiscreteTable.from_counts(counts, n_x=2)
    r_exact = solve_ctm_bounds(emp_tbl, query="ate", sample_tol=0.0)
    tol = emp_tbl.hoeffding_radius(alpha=0.05)
    r_tol = solve_ctm_bounds(emp_tbl, query="ate", sample_tol=tol)
    assert r_tol.lower <= r_exact.lower + 1e-5
    assert r_tol.upper >= r_exact.upper - 1e-5
    assert r_tol.lower <= true_ate + 1e-5 <= r_tol.upper + 1e-5


def test_fork_causal_falsification_detects_lp_blind_incompatibility() -> None:
    # Classic XOR-correlated M=Y on X=0 (and X=1) with zero noise:
    # P(X=0, M=0, Y=0) = P(X=0, M=1, Y=1) = 0.25, P(X=1, M=0, Y=0) = P(X=1, M=1, Y=1) = 0.25
    # Under G_fork (r_M _|_ r_Y), M and Y must be independent given X=x when P(X=x)=1/2?
    # Even simpler: P(X=0, M=0, Y=0)=0.45, P(X=0, M=1, Y=1)=0.45, P(X=1, M=0, Y=1)=0.05, P(X=1, M=1, Y=0)=0.05
    # LP cannot see r_M _|_ r_Y, whereas Hall-L2 detects strong incompatibility!
    p_incompat = np.array([0.45, 0.0, 0.0, 0.45, 0.0, 0.05, 0.05, 0.0])
    tbl_bad = DiscreteTable.from_probabilities(p_incompat, n_x=2)
    res_bad = falsify_graph(tbl_bad, graph="fork")
    assert res_bad.lp_compatible is True
    assert res_bad.compatible is False
    assert res_bad.violation > 0.05

    # Realizable fork table must pass as compatible with violation == 0
    rng = np.random.default_rng(19)
    from itertools import product

    rm_list = list(product([0, 1], repeat=2))
    ry_list = list(product([0, 1], repeat=2))
    m_mat = np.outer(rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4)))
    px1 = rng.uniform(0.0, 1.0, size=(4, 4))
    p_good = np.zeros(8)
    for i, rm in enumerate(rm_list):
        for j, ry in enumerate(ry_list):
            p_good[0 * 4 + rm[0] * 2 + ry[0]] += m_mat[i, j] * (1.0 - px1[i, j])
            p_good[1 * 4 + rm[1] * 2 + ry[1]] += m_mat[i, j] * px1[i, j]
    res_good = falsify_graph(DiscreteTable.from_probabilities(p_good, n_x=2), graph="fork")
    assert res_good.compatible is True
    assert res_good.violation == 0.0


def test_3dose_ctm_lazy_hall_l2_tightens_lp() -> None:
    rng = np.random.default_rng(2026)
    tbl = _sample_realizable_ctm_table(rng, n_x=3)
    r_ate20 = solve_ctm_bounds(tbl, query="ate_2_0", max_rounds=4)
    assert r_ate20.lp_lower - 1e-5 <= r_ate20.lower <= r_ate20.upper <= r_ate20.lp_upper + 1e-5
    assert r_ate20.width < r_ate20.lp_width


def test_cli_graph_bounds_and_falsify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tbl_path = tmp_path / "fork_bad.json"
    tbl_path.write_text(
        json.dumps({"n_x": 2, "probs": [0.45, 0.0, 0.0, 0.45, 0.0, 0.05, 0.05, 0.0]}),
        encoding="utf-8",
    )
    rc = main(["falsify-graph", "--table-json", str(tbl_path), "--graph", "fork"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["compatible"] is False and out["lp_compatible"] is True

    ctm_path = tmp_path / "ctm.json"
    rng = np.random.default_rng(42)
    tbl, _, _ = _true_ctm_ate_and_pn(rng)
    ctm_path.write_text(json.dumps({"n_x": 2, "probs": tbl.probs.tolist()}), encoding="utf-8")
    rc = main(["graph-bounds", "--table-json", str(ctm_path), "--query", "pn"])
    assert rc == 0
    out_b = json.loads(capsys.readouterr().out)
    assert out_b["method"] == "epigraph_hall_l2_clarabel"
    assert out_b["lower"] <= out_b["upper"]
