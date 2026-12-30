"""Universal Hall Projection, Epigraph Min-Cost Flow, and Non-LP Causal Graph Falsification.

100% open-source solver stack (native Clarabel + SciPy HiGHS, zero COPT/CVXPY).

Model specification (2-hyperedge independent-response causal models):
  - `ctm`: Structural chain X -> M -> Y where response mechanisms satisfy R_M _|_ R_Y
    (no unobserved M <-> Y confounding) while treatment selection P(X | R_M, R_Y) is
    unrestricted (permitting X <-> M and X <-> Y confounding). This strictly generalizes
    the identified front-door graph.
  - `fork`: Structural fork X -> M, X -> Y where R_M _|_ R_Y (no unobserved M <-> Y
    confounding) while treatment selection P(X | R_M, R_Y) is unrestricted.

Supports:
  - Binary CTM (n_x = 2): `ate`, `y1`, `y0`, and irreducible Pearl `pn` / `pn_cond`
  - 3-Dose Clinical Trial CTM (n_x = 3): `y0`, `y1`, `y2`, `ate_2_0`, `ate_1_0`, `ate_2_1`
  - Non-LP Causal Graph Falsification (`fork` and `ctm`) with three-state status
    (`falsified`, `not_falsified`, `indeterminate`) and finite-sample tolerance.
"""

from __future__ import annotations

import functools
import time
from itertools import product

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import linprog

from ..domain import validate_finite_real, validate_positive_int
from ..exceptions import ContractError, SolverFailedError
from .moment_sdp import (
    build_localizing_svec_csc,
    check_moment_sdp_feasibility,
    gen_monoms,
    poly_add,
    poly_mul,
    solve_moment_sdp,
)
from .tables import CTMQuery, DiscreteTable, FalsificationResult, GraphBoundResult, GraphKind

_RM_2 = list(product([0, 1], repeat=2))
_RY_2 = list(product([0, 1], repeat=2))
_RM_3 = list(product([0, 1], repeat=3))


def _build_obs_structure(
    graph: GraphKind,
    n_x: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[set[int]], list[tuple[int, ...]]]:
    """Build observational linear map A_obs (4*n_x x n_q) and per-response observation map."""
    rm_list = _RM_2 if n_x == 2 else _RM_3
    n_a = len(rm_list)
    n_b = len(_RY_2)
    n_u = n_a * n_b
    n_obs = 4 * n_x
    n_q = n_x * n_u

    a_obs = np.zeros((n_obs, n_q), dtype=np.float64)
    obs_map = np.zeros((n_x, n_u), dtype=np.int64)
    e_obs: list[set[int]] = []

    for i, rm in enumerate(rm_list):
        for j, ry in enumerate(_RY_2):
            u = i * n_b + j
            s_u: set[int] = set()
            for x in range(n_x):
                m_val = rm[x]
                pval = m_val if graph == "ctm" else x
                y_val = ry[pval]
                o_idx = x * 4 + m_val * 2 + y_val
                obs_map[x, u] = o_idx
                s_u.add(o_idx)
                a_obs[o_idx, x * n_u + u] = 1.0
            e_obs.append(s_u)
    return a_obs, obs_map, e_obs, rm_list


def _solve_lp_bounds(
    a_obs: NDArray[np.float64],
    p_vec: NDArray[np.float64],
    c_vec: NDArray[np.float64],
    sample_tol: float,
) -> tuple[float, float]:
    """Baseline single-hyperedge LP bounds with optional L-inf finite-sample relaxation."""
    _n_obs, n_q = a_obs.shape
    ones_row = np.ones((1, n_q), dtype=np.float64)
    if sample_tol <= 0.0:
        r_lo = linprog(c_vec, A_eq=a_obs, b_eq=p_vec, bounds=(0.0, 1.0), method="highs")
        r_hi = linprog(-c_vec, A_eq=a_obs, b_eq=p_vec, bounds=(0.0, 1.0), method="highs")
    else:
        a_ub = np.vstack([a_obs, -a_obs])
        b_ub = np.concatenate([p_vec + sample_tol, -(p_vec - sample_tol)])
        r_lo = linprog(
            c_vec,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=ones_row,
            b_eq=[1.0],
            bounds=(0.0, 1.0),
            method="highs",
        )
        r_hi = linprog(
            -c_vec,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=ones_row,
            b_eq=[1.0],
            bounds=(0.0, 1.0),
            method="highs",
        )
    for res, tag in ((r_lo, "min"), (r_hi, "max")):
        if not res.success:
            if res.status == 2:
                raise ContractError(
                    f"Observational table is LP-infeasible ({tag}) for the requested graph/tolerance"
                )
            raise SolverFailedError(f"HiGHS LP failed ({tag}, status={res.status}): {res.message}")
    return float(r_lo.fun), float(-r_hi.fun)


def _check_lp_compatible(
    a_obs: NDArray[np.float64],
    p_vec: NDArray[np.float64],
    sample_tol: float,
) -> bool:
    n_q = a_obs.shape[1]
    z = np.zeros(n_q, dtype=np.float64)
    if sample_tol <= 0.0:
        res = linprog(z, A_eq=a_obs, b_eq=p_vec, bounds=(0.0, 1.0), method="highs")
    else:
        a_ub = np.vstack([a_obs, -a_obs])
        b_ub = np.concatenate([p_vec + sample_tol, -(p_vec - sample_tol)])
        res = linprog(
            z,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=np.ones((1, n_q), dtype=np.float64),
            b_eq=[1.0],
            bounds=(0.0, 1.0),
            method="highs",
        )
    if res.success:
        return True
    if res.status == 2:
        return False
    raise SolverFailedError(
        f"HiGHS LP feasibility check failed (status={res.status}): {res.message}"
    )


def _hall_subset_slack_coeff(w_size: int, total_cells: int) -> float:
    """Tight L-inf slack factor for sum_{v in W} P_v given sum_v P_v = 1 and |P_v - P_hat_v| <= eps."""
    return float(min(w_size, total_cells - w_size))


# ==============================================================================
# Precompiled Binary (n_x=2, 6-var) Hall-L2 Engine (CTM & Fork)
# ==============================================================================


class _BinaryHallL2Cache:
    """Precompiled 6-var simplex Hall-L2 (28x28) structures for binary 2-hyperedge graphs."""

    def __init__(self, graph: GraphKind) -> None:
        self.graph = graph
        self.a_obs, self.obs_map, self.e_obs, _ = _build_obs_structure(graph, 2)
        self.nv = 6
        self.e0 = (0,) * self.nv
        self.m1 = gen_monoms(self.nv, 1)  # 7
        self.m2 = gen_monoms(self.nv, 2)  # 28
        self.m4 = gen_monoms(self.nv, 4)  # 210
        self.i4 = {e: i for i, e in enumerate(self.m4)}
        self.n_y = len(self.m4)

        self.ap: list[dict[tuple[int, ...], float]] = [
            {tuple(1 if k == i else 0 for k in range(self.nv)): 1.0} for i in range(3)
        ] + [
            {
                self.e0: 1.0,
                (1, 0, 0, 0, 0, 0): -1.0,
                (0, 1, 0, 0, 0, 0): -1.0,
                (0, 0, 1, 0, 0, 0): -1.0,
            }
        ]
        self.bp: list[dict[tuple[int, ...], float]] = [
            {tuple(1 if k == 3 + j else 0 for k in range(self.nv)): 1.0} for j in range(3)
        ] + [
            {
                self.e0: 1.0,
                (0, 0, 0, 1, 0, 0): -1.0,
                (0, 0, 0, 0, 1, 0): -1.0,
                (0, 0, 0, 0, 0, 1): -1.0,
            }
        ]
        self.ab = [[poly_mul(self.ap[i], self.bp[j], self.nv) for j in range(4)] for i in range(4)]

        self.s_m2 = build_localizing_svec_csc(self.m2, {self.e0: 1.0}, self.i4, self.n_y, self.nv)
        self.s_m1_eye = build_localizing_svec_csc(
            self.m1, {self.e0: 1.0}, self.i4, self.n_y, self.nv
        )
        self.s_simplex: list[tuple[int, sp.csc_matrix]] = [
            (7, build_localizing_svec_csc(self.m1, self.ap[i], self.i4, self.n_y, self.nv))
            for i in range(4)
        ] + [
            (7, build_localizing_svec_csc(self.m1, self.bp[j], self.i4, self.n_y, self.nv))
            for j in range(4)
        ]

        by_h: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for wm in range(1, 255):
            w_bits = tuple(v for v in range(8) if (wm >> v) & 1)
            w_set = set(w_bits)
            h_tup = tuple(
                1 if (int(self.obs_map[0, u]) in w_set and int(self.obs_map[1, u]) in w_set) else 0
                for u in range(16)
            )
            if 0 < sum(h_tup) < 16:
                by_h.setdefault(h_tup, []).append(w_bits)

        self.hall_h_mats: list[tuple[tuple[int, ...], list[tuple[int, ...]], sp.csc_matrix]] = []
        for h_tup, w_list in by_h.items():
            neg_h: dict[tuple[int, ...], float] = {}
            for u, flag in enumerate(h_tup):
                if flag == 1:
                    neg_h = poly_add(neg_h, self.ab[u // 4][u % 4], -1.0)
            s_neg = build_localizing_svec_csc(self.m1, neg_h, self.i4, self.n_y, self.nv)
            self.hall_h_mats.append((h_tup, w_list, s_neg))

        self.c_q: dict[str, NDArray[np.float64]] = {}
        self.obj_y: dict[str, NDArray[np.float64]] = {}
        if graph == "ctm":
            c_y1_mat = np.array([[float(ry[rm[1]]) for ry in _RY_2] for rm in _RM_2])
            c_y0_mat = np.array([[float(ry[rm[0]]) for ry in _RY_2] for rm in _RM_2])
            c_ate_mat = c_y1_mat - c_y0_mat
            for qname, cmat in (("y1", c_y1_mat), ("y0", c_y0_mat), ("ate", c_ate_mat)):
                self.c_q[qname] = np.tile(cmat.ravel(), 2)
                op: dict[tuple[int, ...], float] = {}
                for i in range(4):
                    for j in range(4):
                        if cmat[i, j] != 0.0:
                            op = poly_add(op, self.ab[i][j], float(cmat[i, j]))
                ov = np.zeros(self.n_y, dtype=np.float64)
                for e, v in op.items():
                    ov[self.i4[e]] = v
                self.obj_y[qname] = ov

    def active_hall_cuts(
        self,
        p_vec: NDArray[np.float64],
        sample_tol: float,
    ) -> list[tuple[float, float, sp.csc_matrix]]:
        """Return tightest (rhs_with_tol, slack_coeff, s_neg_h) for every unique Hall mask H."""
        cuts: list[tuple[float, float, sp.csc_matrix]] = []
        for _h_tup, w_list, s_neg in self.hall_h_mats:
            best_rhs = 1.0
            best_c = 0.0
            for w_bits in w_list:
                c_w = _hall_subset_slack_coeff(len(w_bits), 8)
                rhs_w = float(sum(p_vec[v] for v in w_bits)) + c_w * sample_tol
                if rhs_w < best_rhs:
                    best_rhs = rhs_w
                    best_c = c_w
            if best_rhs < 1.0 - 1e-12:
                cuts.append((best_rhs, best_c, s_neg))
        return cuts


@functools.lru_cache(maxsize=4)
def _get_binary_hall_cache(graph: GraphKind) -> _BinaryHallL2Cache:
    return _BinaryHallL2Cache(graph)


# ==============================================================================
# Precompiled Binary CTM Irreducible Pearl PN Epigraph Engine (7-var, 36x36)
# ==============================================================================


class _BinaryPNEpigraphCache:
    """Precompiled 7-var (alpha, beta, tau) Epigraph Min-Cost Flow Hall-L2 engine for Pearl PN."""

    def __init__(self) -> None:
        self.a_obs, self.obs_map, _, _ = _build_obs_structure("ctm", 2)
        self.c_pn = np.zeros((2, 16), dtype=np.float64)
        for i, rm in enumerate(_RM_2):
            for j, ry in enumerate(_RY_2):
                u = i * 4 + j
                self.c_pn[1, u] = float(ry[rm[1]] == 1 and ry[rm[0]] == 0)
        self.c_pn_32 = self.c_pn.ravel()

        self.nv = 7
        self.e0 = (0,) * self.nv
        self.m1 = gen_monoms(self.nv, 1)  # 8
        self.m2 = gen_monoms(self.nv, 2)  # 36
        self.m4 = gen_monoms(self.nv, 4)  # 330
        self.i4 = {e: i for i, e in enumerate(self.m4)}
        self.n_y = len(self.m4)

        self.ap: list[dict[tuple[int, ...], float]] = [
            {tuple(1 if k == i else 0 for k in range(self.nv)): 1.0} for i in range(3)
        ] + [
            {
                self.e0: 1.0,
                (1, 0, 0, 0, 0, 0, 0): -1.0,
                (0, 1, 0, 0, 0, 0, 0): -1.0,
                (0, 0, 1, 0, 0, 0, 0): -1.0,
            }
        ]
        self.bp: list[dict[tuple[int, ...], float]] = [
            {tuple(1 if k == 3 + j else 0 for k in range(self.nv)): 1.0} for j in range(3)
        ] + [
            {
                self.e0: 1.0,
                (0, 0, 0, 1, 0, 0, 0): -1.0,
                (0, 0, 0, 0, 1, 0, 0): -1.0,
                (0, 0, 0, 0, 0, 1, 0): -1.0,
            }
        ]
        self.ab = [[poly_mul(self.ap[i], self.bp[j], self.nv) for j in range(4)] for i in range(4)]
        self.tau_p = {(0, 0, 0, 0, 0, 0, 1): 1.0}
        self.tau_idx = self.i4[(0, 0, 0, 0, 0, 0, 1)]

        self.s_m2 = build_localizing_svec_csc(self.m2, {self.e0: 1.0}, self.i4, self.n_y, self.nv)
        self.s_m1_eye = build_localizing_svec_csc(
            self.m1, {self.e0: 1.0}, self.i4, self.n_y, self.nv
        )
        self.s_base: list[tuple[int, sp.csc_matrix]] = (
            [
                (8, build_localizing_svec_csc(self.m1, self.ap[i], self.i4, self.n_y, self.nv))
                for i in range(4)
            ]
            + [
                (8, build_localizing_svec_csc(self.m1, self.bp[j], self.i4, self.n_y, self.nv))
                for j in range(4)
            ]
            + [
                (8, build_localizing_svec_csc(self.m1, self.tau_p, self.i4, self.n_y, self.nv)),
                (
                    8,
                    build_localizing_svec_csc(
                        self.m1,
                        poly_add({self.e0: 1.0}, self.tau_p, -1.0),
                        self.i4,
                        self.n_y,
                        self.nv,
                    ),
                ),
            ]
        )

        mr, mc, mv = [], [], []
        for u in range(16):
            for e, v in self.ab[u // 4][u % 4].items():
                mr.append(u)
                mc.append(self.i4[e])
                mv.append(v)
        self.a_ym = sp.csc_matrix((mv, (mr, mc)), shape=(16, self.n_y), dtype=np.float64)

        by_h: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for wm in range(1, 255):
            w_bits = tuple(v for v in range(8) if (wm >> v) & 1)
            w_set = set(w_bits)
            h_tup = tuple(
                1 if (int(self.obs_map[0, u]) in w_set and int(self.obs_map[1, u]) in w_set) else 0
                for u in range(16)
            )
            if 0 < sum(h_tup) < 16:
                by_h.setdefault(h_tup, []).append(w_bits)

        self.hall_h_mats: list[tuple[list[tuple[int, ...]], sp.csc_matrix]] = []
        for h_tup, w_list in by_h.items():
            neg_h: dict[tuple[int, ...], float] = {}
            for u, flag in enumerate(h_tup):
                if flag == 1:
                    neg_h = poly_add(neg_h, self.ab[u // 4][u % 4], -1.0)
            self.hall_h_mats.append(
                (w_list, build_localizing_svec_csc(self.m1, neg_h, self.i4, self.n_y, self.nv))
            )

        self.a_du = np.zeros((32, 24), dtype=np.float64)
        for r in range(2):
            for u in range(16):
                self.a_du[r * 16 + u, int(self.obs_map[r, u])] = -1.0
                self.a_du[r * 16 + u, 8 + u] = -1.0


@functools.lru_cache(maxsize=1)
def _get_pn_epigraph_cache() -> _BinaryPNEpigraphCache:
    return _BinaryPNEpigraphCache()


# ==============================================================================
# Precompiled 3-Dose Clinical Trial CTM (n_x=3, 10-var, 66x66) Lazy Hall-L2 Engine
# ==============================================================================


class _ThreeDoseHallL2Cache:
    """Precompiled 10-var Hall-L2 (66x66) engine for 3-dose CTM with exact 12-cell subset oracle."""

    def __init__(self) -> None:
        self.a_obs, self.obs_map, self.e_obs, _ = _build_obs_structure("ctm", 3)
        self.nv = 10
        self.e0 = (0,) * self.nv
        self.m1 = gen_monoms(self.nv, 1)  # 11
        self.m2 = gen_monoms(self.nv, 2)  # 66
        self.m4 = gen_monoms(self.nv, 4)  # 1001
        self.i4 = {e: i for i, e in enumerate(self.m4)}
        self.n_y = len(self.m4)

        self.ap: list[dict[tuple[int, ...], float]] = [
            {tuple(1 if k == i else 0 for k in range(self.nv)): 1.0} for i in range(7)
        ] + [
            {
                self.e0: 1.0,
                **{tuple(1 if k == i else 0 for k in range(self.nv)): -1.0 for i in range(7)},
            }
        ]
        self.bp: list[dict[tuple[int, ...], float]] = [
            {tuple(1 if k == 7 + j else 0 for k in range(self.nv)): 1.0} for j in range(3)
        ] + [
            {
                self.e0: 1.0,
                **{tuple(1 if k == 7 + j else 0 for k in range(self.nv)): -1.0 for j in range(3)},
            }
        ]
        self.ab = [[poly_mul(self.ap[i], self.bp[j], self.nv) for j in range(4)] for i in range(8)]
        self.s_m2 = build_localizing_svec_csc(self.m2, {self.e0: 1.0}, self.i4, self.n_y, self.nv)
        self.s_simplex: list[tuple[int, sp.csc_matrix]] = [
            (11, build_localizing_svec_csc(self.m1, self.ap[i], self.i4, self.n_y, self.nv))
            for i in range(8)
        ] + [
            (11, build_localizing_svec_csc(self.m1, self.bp[j], self.i4, self.n_y, self.nv))
            for j in range(4)
        ]

        mr, mc, mv = [], [], []
        for i in range(8):
            for j in range(4):
                for e, v in self.ab[i][j].items():
                    mr.append(i * 4 + j)
                    mc.append(self.i4[e])
                    mv.append(v)
        self.a_ym = sp.csc_matrix((mv, (mr, mc)), shape=(32, self.n_y), dtype=np.float64)

        # Precompute exact vectorized 12-cell subset matrices for exact separation under any sample_tol!
        # Only 2^12 - 2 = 4094 non-trivial subsets -> matrix multiply takes < 0.2 ms with ZERO rounding!
        w_masks = np.arange(1, (1 << 12) - 1, dtype=np.int32)
        w_bits = ((w_masks[:, None] >> np.arange(12, dtype=np.int32)[None, :]) & 1).astype(
            np.float64
        )
        w_sizes = np.sum(w_bits, axis=1)
        slack_coeffs = np.minimum(w_sizes, 12.0 - w_sizes)
        # Response u is covered by W iff all 3 of its observed cells are in W
        u_req_mask = np.array(
            [
                (1 << int(self.obs_map[0, u]))
                | (1 << int(self.obs_map[1, u]))
                | (1 << int(self.obs_map[2, u]))
                for u in range(32)
            ],
            dtype=np.int32,
        )
        h_mat = ((w_masks[:, None] & u_req_mask[None, :]) == u_req_mask[None, :]).astype(np.float64)
        h_sums = np.sum(h_mat, axis=1)
        non_triv = (h_sums > 0) & (h_sums < 32)
        self.sep_w_bits = w_bits[non_triv]
        self.sep_slack = slack_coeffs[non_triv]
        self.sep_h_mat = h_mat[non_triv]

        c_arms = [np.array([[float(ry[rm[x]]) for ry in _RY_2] for rm in _RM_3]) for x in range(3)]
        c_mats = {
            "y0": c_arms[0],
            "y1": c_arms[1],
            "y2": c_arms[2],
            "ate": c_arms[1] - c_arms[0],
            "ate_1_0": c_arms[1] - c_arms[0],
            "ate_2_0": c_arms[2] - c_arms[0],
            "ate_2_1": c_arms[2] - c_arms[1],
        }
        self.c_q: dict[str, NDArray[np.float64]] = {}
        self.obj_y: dict[str, NDArray[np.float64]] = {}
        for qname, cmat in c_mats.items():
            self.c_q[qname] = np.tile(cmat.ravel(), 3)
            op: dict[tuple[int, ...], float] = {}
            for i in range(8):
                for j in range(4):
                    if cmat[i, j] != 0.0:
                        op = poly_add(op, self.ab[i][j], float(cmat[i, j]))
            ov = np.zeros(self.n_y, dtype=np.float64)
            for e, v in op.items():
                ov[self.i4[e]] = v
            self.obj_y[qname] = ov

    def separate_exact(
        self,
        m_hat: NDArray[np.float64],
        p_vec: NDArray[np.float64],
        sample_tol: float,
    ) -> tuple[float, float, NDArray[np.int64]]:
        """Exact zero-rounding separation over all 4,094 subsets with exact min(|W|, 12-|W|) slack."""
        rhs_all = self.sep_w_bits @ p_vec + self.sep_slack * sample_tol
        lhs_all = self.sep_h_mat @ m_hat
        viols = lhs_all - rhs_all
        best_i = int(np.argmax(viols))
        return (
            float(viols[best_i]),
            float(rhs_all[best_i]),
            self.sep_h_mat[best_i].astype(np.int64),
        )


@functools.lru_cache(maxsize=1)
def _get_3dose_hall_cache() -> _ThreeDoseHallL2Cache:
    return _ThreeDoseHallL2Cache()


# ==============================================================================
# Public Solvers
# ==============================================================================


def solve_ctm_bounds(
    table: DiscreteTable,
    *,
    query: CTMQuery = "ate",
    sample_tol: float = 0.0,
    max_rounds: int = 8,
) -> GraphBoundResult:
    """Compute non-LP partial identification bounds on the 2-hyperedge CTM model."""
    tol_v = validate_finite_real(sample_tol, "sample_tol")
    if tol_v < 0.0:
        raise ContractError(f"sample_tol must be >= 0, got {sample_tol}")
    rounds_i = validate_positive_int(max_rounds, "max_rounds", min_value=1)
    t0 = time.perf_counter()

    if table.n_x == 2:
        if query in ("pn", "pn_cond"):
            return _solve_binary_ctm_pn(table, query=query, sample_tol=tol_v, max_rounds=rounds_i)
        if query not in ("ate", "y1", "y0"):
            raise ContractError(f"Unsupported query {query!r} for binary CTM (n_x=2)")

        cache = _get_binary_hall_cache("ctm")
        lp_lo, lp_hi = _solve_lp_bounds(cache.a_obs, table.probs, cache.c_q[query], tol_v)
        cuts = cache.active_hall_cuts(table.probs, tol_v)
        psd_blocks: list[tuple[int, sp.csc_matrix]] = [(28, cache.s_m2)] + list(cache.s_simplex)
        for rhs_v, _c_w, s_neg in cuts:
            psd_blocks.append((7, rhs_v * cache.s_m1_eye + s_neg))

        eq_a = sp.csc_matrix(([1.0], ([0], [cache.i4[cache.e0]])), shape=(1, cache.n_y))
        eq_b = np.array([1.0], dtype=np.float64)
        ov = cache.obj_y[query]

        lo_val, _, st_lo = solve_moment_sdp(ov, psd_blocks, eq_a=eq_a, eq_b=eq_b)
        hi_neg, _, st_hi = solve_moment_sdp(-ov, psd_blocks, eq_a=eq_a, eq_b=eq_b)
        hi_val = -hi_neg
        return GraphBoundResult(
            graph="ctm",
            query=query,
            method="hall_l2_clarabel",
            lower=lo_val,
            upper=hi_val,
            lp_lower=lp_lo,
            lp_upper=lp_hi,
            sample_tol=tol_v,
            meta={
                "n_x": 2,
                "n_hall_cuts": len(cuts),
                "status": [st_lo, st_hi],
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    cache3 = _get_3dose_hall_cache()
    if query not in cache3.obj_y:
        raise ContractError(
            f"Unsupported query {query!r} for 3-dose CTM (n_x=3); expected one of {sorted(cache3.obj_y)}"
        )
    lp_lo, lp_hi = _solve_lp_bounds(cache3.a_obs, table.probs, cache3.c_q[query], tol_v)
    lo_val, r_lo, c_lo = _solve_3dose_lazy_hall(
        cache3, table.probs, cache3.obj_y[query], "min", tol_v, rounds_i
    )
    hi_val, r_hi, c_hi = _solve_3dose_lazy_hall(
        cache3, table.probs, cache3.obj_y[query], "max", tol_v, rounds_i
    )
    return GraphBoundResult(
        graph="ctm",
        query=query,
        method="lazy_hall_l2_3dose_clarabel",
        lower=lo_val,
        upper=hi_val,
        lp_lower=lp_lo,
        lp_upper=lp_hi,
        sample_tol=tol_v,
        meta={
            "n_x": 3,
            "rounds": [r_lo, r_hi],
            "cuts_enforced": [c_lo, c_hi],
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    )


def _solve_3dose_lazy_hall(
    cache: _ThreeDoseHallL2Cache,
    p_vec: NDArray[np.float64],
    ov: NDArray[np.float64],
    sense: str,
    sample_tol: float,
    max_rounds: int,
) -> tuple[float, int, int]:
    # Map mask bytes -> (best_rhs, h_vec, compiled_csc) so tighter RHS for same mask replaces weaker cut
    cuts_by_mask: dict[bytes, tuple[float, NDArray[np.int64], sp.csc_matrix]] = {}

    def compile_cut(rhs_v: float, h_vec: NDArray[np.int64]) -> sp.csc_matrix:
        g: dict[tuple[int, ...], float] = {cache.e0: rhs_v}
        for u in range(32):
            if h_vec[u] == 1:
                g = poly_add(g, cache.ab[u // 4][u % 4], -1.0)
        return build_localizing_svec_csc(cache.m1, g, cache.i4, cache.n_y, cache.nv)

    def upsert_cut(rhs_v: float, h_vec: NDArray[np.int64]) -> bool:
        if not (0 < int(h_vec.sum()) < 32 and rhs_v < 1.0 - 1e-12):
            return False
        key = h_vec.tobytes()
        prev = cuts_by_mask.get(key)
        if prev is not None and rhs_v >= prev[0] - 1e-12:
            return False
        cuts_by_mask[key] = (float(rhs_v), h_vec, compile_cut(float(rhs_v), h_vec))
        return True

    # Seed 12 single-complement cuts + top-8 tightest 3-cell cross-arm cuts
    for v in range(12):
        w_set = set(range(12)) - {v}
        h_v = np.array(
            [1 if cache.e_obs[u].issubset(w_set) else 0 for u in range(32)], dtype=np.int64
        )
        upsert_cut(1.0 - float(p_vec[v]) + sample_tol, h_v)
    triples: list[tuple[float, NDArray[np.int64]]] = []
    for o0 in range(4):
        for o1 in range(4, 8):
            for o2 in range(8, 12):
                w_set = {o0, o1, o2}
                h_v = np.array(
                    [1 if cache.e_obs[u].issubset(w_set) else 0 for u in range(32)], dtype=np.int64
                )
                rhs_3 = float(p_vec[o0] + p_vec[o1] + p_vec[o2]) + 3.0 * sample_tol
                if 0 < int(h_v.sum()) < 32 and rhs_3 < 1.0 - 1e-12:
                    triples.append((rhs_3, h_v))
    triples.sort(key=lambda item: item[0])
    for rhs_3, h_v in triples[:8]:
        upsert_cut(rhs_3, h_v)

    eq_a = sp.csc_matrix(([1.0], ([0], [cache.i4[cache.e0]])), shape=(1, cache.n_y))
    eq_b = np.array([1.0], dtype=np.float64)
    q_obj = -ov if sense == "max" else ov

    val: float | None = None
    n_rounds = 0
    enforced_cuts = 0
    for r_i in range(max_rounds):
        n_rounds = r_i + 1
        enforced_cuts = len(cuts_by_mask)
        psd_blocks: list[tuple[int, sp.csc_matrix]] = (
            [(66, cache.s_m2)]
            + list(cache.s_simplex)
            + [(11, item[2]) for item in cuts_by_mask.values()]
        )
        obj_v, y_sol, _ = solve_moment_sdp(q_obj, psd_blocks, eq_a=eq_a, eq_b=eq_b)
        val = -obj_v if sense == "max" else obj_v
        m_hat = np.clip(cache.a_ym @ y_sol, 0.0, 1.0)
        viol, rhs_v, h_v = cache.separate_exact(m_hat, p_vec, sample_tol)
        if viol < 1e-4 or not upsert_cut(rhs_v, h_v):
            break
    if val is None:
        raise SolverFailedError("3-dose lazy Hall solver completed zero rounds")
    return val, n_rounds, enforced_cuts


def _solve_binary_ctm_pn(
    table: DiscreteTable,
    *,
    query: str,
    sample_tol: float,
    max_rounds: int,
) -> GraphBoundResult:
    """Solve irreducible Pearl PN numerator P(X=1, Y_1=1, Y_0=0) or conditional PN via Epigraph Min-Cost Flow."""
    t0 = time.perf_counter()
    cache = _get_pn_epigraph_cache()
    p_vec = table.probs
    p_x1_y1 = float(p_vec[5] + p_vec[7])
    denom_lo = max(0.0, p_x1_y1 - 2.0 * sample_tol)
    denom_hi = min(1.0, p_x1_y1 + 2.0 * sample_tol)
    if query == "pn_cond" and denom_hi <= 1e-12:
        raise ContractError("Cannot compute conditional PN when admissible P(X=1, Y=1) == 0")

    lp_lo, lp_hi = _solve_lp_bounds(cache.a_obs, p_vec, cache.c_pn_32, sample_tol)

    hall_blocks: list[tuple[int, sp.csc_matrix]] = []
    for w_list, s_neg in cache.hall_h_mats:
        best_rhs = 1.0
        for w_bits in w_list:
            c_w = _hall_subset_slack_coeff(len(w_bits), 8)
            rhs_w = float(sum(p_vec[v] for v in w_bits)) + c_w * sample_tol
            if rhs_w < best_rhs:
                best_rhs = rhs_w
        if best_rhs < 1.0 - 1e-12:
            hall_blocks.append((8, best_rhs * cache.s_m1_eye + s_neg))

    eq_a = sp.csc_matrix(([1.0], ([0], [cache.i4[cache.e0]])), shape=(1, cache.n_y))
    eq_b = np.array([1.0], dtype=np.float64)

    def solve_one(sense: str) -> tuple[float, int, int]:
        sgn = 1.0 if sense == "max" else -1.0
        epi_blocks: list[tuple[int, sp.csc_matrix]] = []

        def add_epi_cut(psi_vec: NDArray[np.float64]) -> None:
            pi_v = np.array(
                [
                    max(
                        sgn * cache.c_pn[0, u] - float(psi_vec[int(cache.obs_map[0, u])]),
                        sgn * cache.c_pn[1, u] - float(psi_vec[int(cache.obs_map[1, u])]),
                    )
                    for u in range(16)
                ],
                dtype=np.float64,
            )
            c0_v = float(psi_vec @ p_vec) + sample_tol * float(np.sum(np.abs(psi_vec)))
            g = poly_add({cache.e0: c0_v}, cache.tau_p, -sgn)
            for u in range(16):
                if abs(float(pi_v[u])) > 1e-12:
                    g = poly_add(g, cache.ab[u // 4][u % 4], float(pi_v[u]))
            epi_blocks.append(
                (8, build_localizing_svec_csc(cache.m1, g, cache.i4, cache.n_y, cache.nv))
            )

        add_epi_cut(np.zeros(8, dtype=np.float64))
        q_obj = np.zeros(cache.n_y, dtype=np.float64)
        q_obj[cache.tau_idx] = -1.0 if sense == "max" else 1.0

        val: float | None = None
        n_rounds = 0
        enforced_cuts = 0
        for r_i in range(max_rounds):
            n_rounds = r_i + 1
            enforced_cuts = len(epi_blocks)
            psd_blocks = [(36, cache.s_m2)] + list(cache.s_base) + hall_blocks + epi_blocks
            obj_v, y_sol, _ = solve_moment_sdp(q_obj, psd_blocks, eq_a=eq_a, eq_b=eq_b)
            val = -obj_v if sense == "max" else obj_v
            m_hat = np.clip(cache.a_ym @ y_sol, 0.0, 1.0)

            if sample_tol <= 0.0:
                res_du = linprog(
                    np.concatenate([p_vec, m_hat]),
                    A_ub=cache.a_du,
                    b_ub=-sgn * cache.c_pn_32,
                    bounds=[(0.0, 0.0)] + [(-100.0, 100.0)] * 23,
                    method="highs",
                )
            else:
                a_du_ext = np.zeros((32 + 16, 32), dtype=np.float64)
                a_du_ext[:32, :24] = cache.a_du
                for k in range(8):
                    a_du_ext[32 + 2 * k, k] = 1.0
                    a_du_ext[32 + 2 * k, 24 + k] = -1.0
                    a_du_ext[32 + 2 * k + 1, k] = -1.0
                    a_du_ext[32 + 2 * k + 1, 24 + k] = -1.0
                b_du_ext = np.concatenate([-sgn * cache.c_pn_32, np.zeros(16, dtype=np.float64)])
                c_du_ext = np.concatenate([p_vec, m_hat, np.full(8, sample_tol, dtype=np.float64)])
                bnds = [(-100.0, 100.0)] * 24 + [(0.0, 100.0)] * 8
                res_du = linprog(
                    c_du_ext, A_ub=a_du_ext, b_ub=b_du_ext, bounds=bnds, method="highs"
                )

            if not res_du.success:
                raise SolverFailedError(
                    f"Min-Cost Flow separation LP failed (status={res_du.status}): {res_du.message}"
                )
            du_val = float(res_du.fun)
            if (sgn * val - du_val) < 1e-4:
                break
            add_epi_cut(res_du.x[:8])

        if val is None:
            raise SolverFailedError("Epigraph Hall solver completed zero rounds")
        return val, n_rounds, enforced_cuts

    lo_num, r_lo, c_lo = solve_one("min")
    hi_num, r_hi, c_hi = solve_one("max")

    # Sanity-check numerator bounds against event probability P(X=1, Y=1) <= denom_hi
    if lo_num > denom_hi + 1e-5 or hi_num < -1e-5 or lo_num > hi_num + 1e-5:
        raise SolverFailedError(
            f"Numerically inconsistent PN numerator bounds [{lo_num:.3e}, {hi_num:.3e}] "
            f"for admissible P(X=1, Y=1) <= {denom_hi:.3e}"
        )

    positivity_warning = False
    if query == "pn_cond":
        # Conservative conditioning when denominator scale is tiny relative to solver precision (~1e-6)
        if denom_hi <= 1e-5:
            positivity_warning = True
            lo_out, hi_out = 0.0, 1.0
            lp_lo_out, lp_hi_out = 0.0, 1.0
        else:
            lo_out = max(0.0, min(1.0, max(0.0, lo_num) / denom_hi))
            lp_lo_out = max(0.0, min(1.0, max(0.0, lp_lo) / denom_hi))
            if denom_lo <= 1e-5:
                positivity_warning = True
                hi_out = 1.0
                lp_hi_out = 1.0
            else:
                hi_out = max(0.0, min(1.0, min(denom_lo, hi_num) / denom_lo))
                lp_hi_out = max(0.0, min(1.0, min(denom_lo, lp_hi) / denom_lo))
    else:
        lo_out, hi_out, lp_lo_out, lp_hi_out = lo_num, hi_num, lp_lo, lp_hi

    return GraphBoundResult(
        graph="ctm",
        query=query,
        method="epigraph_hall_l2_clarabel",
        lower=lo_out,
        upper=hi_out,
        lp_lower=lp_lo_out,
        lp_upper=lp_hi_out,
        sample_tol=sample_tol,
        meta={
            "n_x": 2,
            "rounds": [r_lo, r_hi],
            "epigraph_cuts_enforced": [c_lo, c_hi],
            "p_x1_y1": p_x1_y1,
            "denom_interval": [denom_lo, denom_hi],
            "positivity_warning": positivity_warning,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    )


def falsify_graph(
    table: DiscreteTable,
    *,
    graph: GraphKind = "fork",
    sample_tol: float = 0.0,
    tol_compatible: float = 1e-4,
) -> FalsificationResult:
    """Test Level-2 Hall relaxation compatibility of an observational table with a non-LP graph.

    Directly checks feasibility at `decision_tol = sample_tol + tol_compatible` using a strict
    three-state Clarabel outcome (`feasible`, `infeasible`, `indeterminate`) before bisecting
    for the relaxation distance bracket `[violation_lower, violation_upper]`.
    """
    if table.n_x != 2:
        raise ContractError("falsify_graph currently supports binary treatments (n_x=2)")
    if graph not in ("fork", "ctm"):
        raise ContractError(f"Unsupported graph {graph!r}; expected 'fork' or 'ctm'")
    tol_v = validate_finite_real(sample_tol, "sample_tol")
    tol_c = validate_finite_real(tol_compatible, "tol_compatible")
    if tol_v < 0.0:
        raise ContractError(f"sample_tol must be >= 0, got {sample_tol}")
    if tol_c < 0.0:
        raise ContractError(f"tol_compatible must be >= 0, got {tol_compatible}")

    t0 = time.perf_counter()
    cache = _get_binary_hall_cache(graph)
    lp_ok = _check_lp_compatible(cache.a_obs, table.probs, tol_v)

    eq_a = sp.csc_matrix(([1.0], ([0], [cache.i4[cache.e0]])), shape=(1, cache.n_y))
    eq_b = np.array([1.0], dtype=np.float64)

    def check_at(delta: float) -> tuple[str, str]:
        cuts = cache.active_hall_cuts(table.probs, delta)
        psd_blocks: list[tuple[int, sp.csc_matrix]] = [(28, cache.s_m2)] + list(cache.s_simplex)
        for rhs_v, _c_w, s_neg in cuts:
            psd_blocks.append((7, rhs_v * cache.s_m1_eye + s_neg))
        return check_moment_sdp_feasibility(psd_blocks, eq_a=eq_a, eq_b=eq_b, n_vars=cache.n_y)

    n_solves = 0
    decision_tol = tol_v + tol_c

    # 1. Fast path at delta = 0
    out0, st0 = check_at(0.0)
    n_solves += 1
    if out0 == "feasible":
        return FalsificationResult(
            graph=graph,
            status="not_falsified",
            compatible=True,
            violation=0.0,
            violation_lower=0.0,
            violation_upper=0.0,
            lp_compatible=lp_ok,
            sample_tol=tol_v,
            meta={
                "n_solves": n_solves,
                "solver_status": st0,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    # 2. Direct test at the decision threshold `sample_tol + tol_compatible` (prevents bisection rounding false rejection!)
    if decision_tol > 0.0:
        out_dec, st_dec = check_at(decision_tol)
        n_solves += 1
    else:
        out_dec, st_dec = out0, st0

    if out_dec == "indeterminate":
        return FalsificationResult(
            graph=graph,
            status="indeterminate",
            compatible=None,
            violation=0.0,
            violation_lower=0.0,
            violation_upper=1.0,
            lp_compatible=lp_ok,
            sample_tol=tol_v,
            meta={
                "n_solves": n_solves,
                "solver_status": st_dec,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    if out_dec == "feasible":
        # Compatible within `decision_tol`; return conservative bracket [0, decision_tol]
        return FalsificationResult(
            graph=graph,
            status="not_falsified",
            compatible=True,
            violation=0.0,
            violation_lower=0.0,
            violation_upper=decision_tol,
            lp_compatible=lp_ok,
            sample_tol=tol_v,
            meta={
                "n_solves": n_solves,
                "solver_status": st_dec,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    # 3. Confirmed primal-infeasible at `decision_tol` -> falsified! Verify upper bracket before bisecting.
    lo_d = decision_tol
    hi_d = max(0.5, decision_tol * 2.0)
    hi_d = min(hi_d, 1.0)
    out_hi, st_hi = check_at(hi_d)
    n_solves += 1
    if out_hi != "feasible" and hi_d < 1.0:
        hi_d = 1.0
        out_hi, st_hi = check_at(hi_d)
        n_solves += 1

    if out_hi == "feasible":
        for _ in range(16):
            if (hi_d - lo_d) <= 2e-4:
                break
            mid = 0.5 * (lo_d + hi_d)
            if mid in (lo_d, hi_d):
                break
            out_m, _ = check_at(mid)
            n_solves += 1
            if out_m == "feasible":
                hi_d = mid
            elif out_m == "infeasible":
                lo_d = mid
            else:
                break

    return FalsificationResult(
        graph=graph,
        status="falsified",
        compatible=False,
        violation=lo_d,
        violation_lower=lo_d,
        violation_upper=hi_d,
        lp_compatible=lp_ok,
        sample_tol=tol_v,
        meta={
            "n_solves": n_solves,
            "solver_status": st_dec,
            "upper_bracket_status": st_hi,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    )


__all__: list[str] = [
    "solve_ctm_bounds",
    "falsify_graph",
]
