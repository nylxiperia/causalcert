"""Native Clarabel CSC moment & localizing matrix SDP builder (zero CVXPY dependency)."""

from __future__ import annotations

import math
from typing import Any, Literal

import clarabel as _clarabel_mod
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..exceptions import SolverFailedError

clarabel: Any = _clarabel_mod
SQRT2 = math.sqrt(2.0)

FeasibilityOutcome = Literal["feasible", "infeasible", "indeterminate"]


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


def _run_clarabel_raw(
    q_obj: NDArray[np.float64],
    psd_blocks: list[tuple[int, sp.csc_matrix]],
    *,
    eq_a: sp.csc_matrix,
    eq_b: NDArray[np.float64],
    nn_a: sp.csc_matrix | None = None,
    nn_b: NDArray[np.float64] | None = None,
) -> Any:
    n_vars = int(q_obj.size)
    a_parts: list[sp.csc_matrix] = [eq_a]
    b_parts: list[NDArray[np.float64]] = [eq_b]
    cones: list[object] = [clarabel.ZeroConeT(eq_a.shape[0])]

    if nn_a is not None and nn_b is not None and nn_a.shape[0] > 0:
        a_parts.append(nn_a)
        b_parts.append(nn_b)
        cones.append(clarabel.NonnegativeConeT(nn_a.shape[0]))

    for dim, s_mat in psd_blocks:
        a_parts.append(-s_mat)
        b_parts.append(np.zeros(s_mat.shape[0], dtype=np.float64))
        cones.append(clarabel.PSDTriangleConeT(dim))

    p_mat = sp.csc_matrix((n_vars, n_vars), dtype=np.float64)
    a_mat = sp.vstack(a_parts, format="csc")
    b_vec = np.concatenate(b_parts)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(p_mat, q_obj.astype(np.float64), a_mat, b_vec, cones, settings)
    return solver.solve()


def solve_moment_sdp(
    q_obj: NDArray[np.float64],
    psd_blocks: list[tuple[int, sp.csc_matrix]],
    *,
    eq_a: sp.csc_matrix,
    eq_b: NDArray[np.float64],
    nn_a: sp.csc_matrix | None = None,
    nn_b: NDArray[np.float64] | None = None,
    max_almost_resid: float = 5e-5,
    max_almost_gap: float = 5e-4,
) -> tuple[float, NDArray[np.float64], str]:
    """Solve `min q_obj @ x` subject to eq_a @ x == eq_b, nn_a @ x <= nn_b, S_k @ x in PSD(d_k).

    Accepts `Solved` unconditionally, and accepts `AlmostSolved` ONLY when Clarabel's actual
    primal/dual residuals and duality gap meet tight quantitative thresholds.
    """
    sol = _run_clarabel_raw(q_obj, psd_blocks, eq_a=eq_a, eq_b=eq_b, nn_a=nn_a, nn_b=nn_b)
    st = sol.status
    obj = float(sol.obj_val)
    if not math.isfinite(obj):
        raise SolverFailedError(f"Clarabel returned non-finite objective {obj!r}")

    if st == clarabel.SolverStatus.Solved:
        return obj, np.array(sol.x, dtype=np.float64), str(st)

    if st == clarabel.SolverStatus.AlmostSolved:
        r_p = float(sol.r_prim)
        r_d = float(sol.r_dual)
        gap = abs(obj - float(sol.obj_val_dual))
        if (
            math.isfinite(r_p)
            and math.isfinite(r_d)
            and math.isfinite(gap)
            and max(r_p, r_d) <= max_almost_resid
            and gap <= max_almost_gap
        ):
            return obj, np.array(sol.x, dtype=np.float64), str(st)
        raise SolverFailedError(
            f"Clarabel AlmostSolved rejected due to large residuals "
            f"(r_prim={r_p:.2e}, r_dual={r_d:.2e}, gap={gap:.2e})"
        )

    raise SolverFailedError(f"Clarabel moment SDP failed with status={st}")


def _diag_svec_col(dim: int) -> sp.csc_matrix:
    """Column vector svec(I_dim) for Slater-guaranteed min-slack feasibility SDP."""
    rows = [k * (k + 1) // 2 + k for k in range(dim)]
    vals = [1.0] * dim
    return sp.csc_matrix(
        (vals, (rows, [0] * dim)), shape=(dim * (dim + 1) // 2, 1), dtype=np.float64
    )


def check_moment_sdp_feasibility(
    psd_blocks: list[tuple[int, sp.csc_matrix]],
    *,
    eq_a: sp.csc_matrix,
    eq_b: NDArray[np.float64],
    n_vars: int,
    max_almost_resid: float = 5e-5,
    max_almost_gap: float = 5e-4,
    infeas_tol: float = 1e-5,
    feas_tol: float = 1e-6,
) -> tuple[FeasibilityOutcome, str]:
    """Slater-guaranteed three-state feasibility check: min t s.t. L_k(y) + t*I >= 0, t >= -1.

    Adding scalar shift `t` guarantees strict primal interior (Slater's condition) for both
    feasible and infeasible tables, eliminating singular-pivot `NumericalError` at boundaries.
    """
    n_aug = n_vars + 1
    zero_col = sp.csc_matrix((eq_a.shape[0], 1), dtype=np.float64)
    eq_a_aug = sp.hstack([eq_a, zero_col], format="csc")
    # Lower bound -t <= 1 => t >= -1 so primal is always bounded below
    nn_a = sp.csc_matrix(([-1.0], ([0], [n_vars])), shape=(1, n_aug), dtype=np.float64)
    nn_b = np.array([1.0], dtype=np.float64)
    q_t = np.zeros(n_aug, dtype=np.float64)
    q_t[n_vars] = 1.0

    diag_cache: dict[int, sp.csc_matrix] = {}
    aug_blocks: list[tuple[int, sp.csc_matrix]] = []
    for dim, s_mat in psd_blocks:
        d_col = diag_cache.get(dim)
        if d_col is None:
            d_col = _diag_svec_col(dim)
            diag_cache[dim] = d_col
        aug_blocks.append((dim, sp.hstack([s_mat, d_col], format="csc")))

    sol = _run_clarabel_raw(q_t, aug_blocks, eq_a=eq_a_aug, eq_b=eq_b, nn_a=nn_a, nn_b=nn_b)
    st = sol.status
    t_prim = float(sol.obj_val)
    t_dual = float(sol.obj_val_dual)
    if not (math.isfinite(t_prim) and math.isfinite(t_dual)):
        return "indeterminate", str(st)

    accepted = False
    if st == clarabel.SolverStatus.Solved:
        accepted = True
    elif st == clarabel.SolverStatus.AlmostSolved:
        r_p = float(sol.r_prim)
        r_d = float(sol.r_dual)
        gap = abs(t_prim - t_dual)
        if (
            math.isfinite(r_p)
            and math.isfinite(r_d)
            and math.isfinite(gap)
            and max(r_p, r_d) <= max_almost_resid
            and gap <= max_almost_gap
        ):
            accepted = True

    if not accepted:
        return "indeterminate", str(st)
    if t_dual > infeas_tol:
        return "infeasible", f"{st}(t*={t_prim:.2e})"
    if t_prim <= feas_tol:
        return "feasible", f"{st}(t*={t_prim:.2e})"
    return "indeterminate", f"{st}(ambiguous t*={t_prim:.2e})"
