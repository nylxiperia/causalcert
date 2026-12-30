"""Native Clarabel CSC moment & localizing matrix SDP builder (zero CVXPY dependency)."""

from __future__ import annotations

import math
from typing import Any

import clarabel as _clarabel_mod
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..exceptions import SolverFailedError

clarabel: Any = _clarabel_mod
SQRT2 = math.sqrt(2.0)


def gen_monoms(nvars: int, max_deg: int) -> list[tuple[int, ...]]:
    """Generate all nvars-variate exponent tuples of total degree <= max_deg."""
    res: list[tuple[int, ...]] = []

    def rec(idx: int, rem: int, cur: list[int]) -> None:
        if idx == nvars:
            res.append(tuple(cur))
            return
        for d in range(rem + 1):
            cur.append(d)
            rec(idx + 1, rem - d, cur)
            cur.pop()

    rec(0, max_deg, [])
    res.sort(key=lambda e: (sum(e), e))
    return res


def poly_mul(
    p1: dict[tuple[int, ...], float],
    p2: dict[tuple[int, ...], float],
    nvars: int,
) -> dict[tuple[int, ...], float]:
    out: dict[tuple[int, ...], float] = {}
    for e1, v1 in p1.items():
        for e2, v2 in p2.items():
            e = tuple(e1[k] + e2[k] for k in range(nvars))
            out[e] = out.get(e, 0.0) + v1 * v2
    return {e: v for e, v in out.items() if abs(v) > 1e-15}


def poly_add(
    p1: dict[tuple[int, ...], float],
    p2: dict[tuple[int, ...], float],
    scale2: float = 1.0,
) -> dict[tuple[int, ...], float]:
    out = dict(p1)
    for e, v in p2.items():
        out[e] = out.get(e, 0.0) + scale2 * v
    return {e: v for e, v in out.items() if abs(v) > 1e-15}


def build_localizing_svec_csc(
    basis: list[tuple[int, ...]],
    p_dict: dict[tuple[int, ...], float],
    idx_map: dict[tuple[int, ...], int],
    n_vars: int,
    n_poly_vars: int,
) -> sp.csc_matrix:
    """Build sparse CSC matrix S such that S @ y == svec(L_p(y)) for Clarabel PSDTriangleConeT.

    `svec` uses Clarabel's column-major upper triangle with sqrt(2) scaling on off-diagonals.
    """
    nb = len(basis)
    n_tri = nb * (nb + 1) // 2
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for c_i in range(nb):
        ec = basis[c_i]
        col_offset = c_i * (c_i + 1) // 2
        for r_i in range(c_i + 1):
            er = basis[r_i]
            e12 = tuple(er[k] + ec[k] for k in range(n_poly_vars))
            tri_row = col_offset + r_i
            scale = 1.0 if r_i == c_i else SQRT2
            for ep, vp in p_dict.items():
                etot = tuple(e12[k] + ep[k] for k in range(n_poly_vars))
                rows.append(tri_row)
                cols.append(idx_map[etot])
                vals.append(scale * vp)
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_tri, n_vars), dtype=np.float64)


def solve_moment_sdp(
    q_obj: NDArray[np.float64],
    psd_blocks: list[tuple[int, sp.csc_matrix]],
    *,
    eq_a: sp.csc_matrix,
    eq_b: NDArray[np.float64],
    nn_a: sp.csc_matrix | None = None,
    nn_b: NDArray[np.float64] | None = None,
    allow_almost_solved: bool = True,
) -> tuple[float, NDArray[np.float64], str]:
    """Solve `min q_obj @ x` subject to eq_a @ x == eq_b, nn_a @ x <= nn_b, S_k @ x in PSD(d_k)."""
    n_vars = int(q_obj.size)
    a_parts: list[sp.csc_matrix] = [eq_a]
    b_parts: list[NDArray[np.float64]] = [eq_b]
    cones: list[object] = [clarabel.ZeroConeT(eq_a.shape[0])]

    if nn_a is not None and nn_b is not None and nn_a.shape[0] > 0:
        a_parts.append(nn_a)
        b_parts.append(nn_b)
        cones.append(clarabel.NonnegativeConeT(nn_a.shape[0]))

    for dim, s_mat in psd_blocks:
        # s = S_k @ x in PSD(dim)  <=>  (-S_k) @ x + s = 0
        a_parts.append(-s_mat)
        b_parts.append(np.zeros(s_mat.shape[0], dtype=np.float64))
        cones.append(clarabel.PSDTriangleConeT(dim))

    p_mat = sp.csc_matrix((n_vars, n_vars), dtype=np.float64)
    a_mat = sp.vstack(a_parts, format="csc")
    b_vec = np.concatenate(b_parts)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(p_mat, q_obj.astype(np.float64), a_mat, b_vec, cones, settings)
    sol = solver.solve()

    ok_statuses = {clarabel.SolverStatus.Solved}
    if allow_almost_solved:
        ok_statuses.add(clarabel.SolverStatus.AlmostSolved)
    if sol.status not in ok_statuses:
        raise SolverFailedError(f"Clarabel moment SDP failed with status={sol.status}")
    return float(sol.obj_val), np.array(sol.x, dtype=np.float64), str(sol.status)
