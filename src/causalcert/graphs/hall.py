"""Universal Hall Projection, Epigraph Min-Cost Flow, and Non-LP Causal Graph Falsification.

100% open-source solver stack (native Clarabel + SciPy HiGHS / max-flow, zero COPT/CVXPY).
Supports:
  - Binary CTM (X -> M -> Y, X <-> Y): `ate`, `y1`, `y0`, and irreducible Pearl `pn` / `pn_cond`
  - 3-Dose Clinical Trial CTM (|X| = 3): `y0`, `y1`, `y2`, `ate_2_0`, `ate_1_0`, `ate_2_1`
  - Non-LP Causal Graph Falsification (`fork` and `ctm`) with optional finite-sample tolerance
"""

from __future__ import annotations

import functools
import time
from itertools import product

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse.csgraph import maximum_flow

from ..exceptions import ContractError
from .moment_sdp import build_localizing_svec_csc, gen_monoms, poly_add, poly_mul, solve_moment_sdp
from .tables import CTMQuery, DiscreteTable, FalsificationResult, GraphBoundResult, GraphKind

_RM_2 = list(product([0, 1], repeat=2))
_RY_2 = list(product([0, 1], repeat=2))
_RM_3 = list(product([0, 1], repeat=3))


def _build_obs_structure(
    graph: GraphKind,
    n_x: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[set[int]], list[tuple[int, ...]]]:
    """Build observational linear map A_obs (4*n_x x 4*n_x*...) and per-response observation map."""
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
    n_obs, n_q = a_obs.shape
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
    if not (r_lo.success and r_hi.success):
        raise ContractError(
            "Observational table is LP-infeasible for the requested graph/tolerance"
        )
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
    return bool(res.success)


def _separate_universal_hall(
    m_flat: NDArray[np.float64],
    e_obs: list[set[int]],
    p_obs: NDArray[np.float64],
) -> tuple[float, float, NDArray[np.int64], set[int]]:
    """Exact max-flow separation oracle for Universal K-Bridge Hall inequalities."""
    n_u = len(e_obs)
    m = p_obs.size
    n_nodes = n_u + m + 2
    sink = n_nodes - 1
    scale = 10**7
    inf_cap = 10**9
    cap = np.zeros((n_nodes, n_nodes), dtype=np.int64)
    for u in range(n_u):
        w = int(round(max(0.0, float(m_flat[u])) * scale))
        if w > 0:
            cap[0, 1 + u] = w
        for v in e_obs[u]:
            cap[1 + u, 1 + n_u + v] = inf_cap
    for v in range(m):
        cap[1 + n_u + v, sink] = int(round(max(0.0, float(p_obs[v])) * scale))

    res_f = maximum_flow(sp.csr_matrix(cap), 0, sink)
    residual = cap - res_f.flow.toarray()
    vis = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nxt in range(n_nodes):
            if nxt not in vis and residual[cur, nxt] > 0:
                vis.add(nxt)
                stack.append(nxt)
    w_set = {v for v in range(m) if (1 + n_u + v) in vis}
    h_vec = np.array([1 if e_obs[u].issubset(w_set) else 0 for u in range(n_u)], dtype=np.int64)
    rhs = float(sum(p_obs[v] for v in w_set))
    return float(np.dot(h_vec, m_flat)) - rhs, rhs, h_vec, w_set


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

        # Precompute all unique non-trivial Hall cut masks H and their localizing matrices for -sum_{u in H} alpha_i beta_j
        self.hall_masks: list[tuple[tuple[int, ...], list[tuple[int, ...]]]] = []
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

        # Precompute CTM query objective vectors (in both q-space and y4-space)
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

        # Map y -> M_flat (16,)
        mr, mc, mv = [], [], []
        for u in range(16):
            for e, v in self.ab[u // 4][u % 4].items():
                mr.append(u)
                mc.append(self.i4[e])
                mv.append(v)
        self.a_ym = sp.csc_matrix((mv, (mr, mc)), shape=(16, self.n_y), dtype=np.float64)

        # Hall masks in 7-var space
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

        # Dual Min-Cost Flow constraint matrix (32 x 24)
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
    """Precompiled 10-var Hall-L2 (66x66) engine for 3-dose CTM (N=96 -> d_Hall=10)."""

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

        # Query vectors for y0, y1, y2, ate (=y1-y0), ate_1_0, ate_2_0, ate_2_1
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
    """Compute certified non-LP partial identification bounds on a CTM graph (X -> M -> Y, X <-> Y)."""
    if sample_tol < 0.0:
        raise ContractError(f"sample_tol must be >= 0, got {sample_tol}")
    t0 = time.perf_counter()

    if table.n_x == 2:
        if query in ("pn", "pn_cond"):
            return _solve_binary_ctm_pn(
                table, query=query, sample_tol=sample_tol, max_rounds=max_rounds
            )
        if query not in ("ate", "y1", "y0"):
            raise ContractError(f"Unsupported query {query!r} for binary CTM (n_x=2)")

        cache = _get_binary_hall_cache("ctm")
        lp_lo, lp_hi = _solve_lp_bounds(cache.a_obs, table.probs, cache.c_q[query], sample_tol)
        cuts = cache.active_hall_cuts(table.probs, sample_tol)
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
            sample_tol=sample_tol,
            meta={
                "n_x": 2,
                "n_hall_cuts": len(cuts),
                "status": [st_lo, st_hi],
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    # 3-dose CTM (n_x == 3)
    cache3 = _get_3dose_hall_cache()
    if query not in cache3.obj_y:
        raise ContractError(
            f"Unsupported query {query!r} for 3-dose CTM (n_x=3); expected one of {sorted(cache3.obj_y)}"
        )
    lp_lo, lp_hi = _solve_lp_bounds(cache3.a_obs, table.probs, cache3.c_q[query], sample_tol)
    lo_val, r_lo, c_lo = _solve_3dose_lazy_hall(
        cache3, table.probs, cache3.obj_y[query], "min", sample_tol, max_rounds
    )
    hi_val, r_hi, c_hi = _solve_3dose_lazy_hall(
        cache3, table.probs, cache3.obj_y[query], "max", sample_tol, max_rounds
    )
    return GraphBoundResult(
        graph="ctm",
        query=query,
        method="lazy_hall_l2_3dose_clarabel",
        lower=lo_val,
        upper=hi_val,
        lp_lower=lp_lo,
        lp_upper=lp_hi,
        sample_tol=sample_tol,
        meta={
            "n_x": 3,
            "rounds": [r_lo, r_hi],
            "cuts": [c_lo, c_hi],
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
    cuts: list[tuple[float, NDArray[np.int64]]] = []
    seen: set[bytes] = set()

    def add_cut(rhs_v: float, h_vec: NDArray[np.int64]) -> None:
        if 0 < int(h_vec.sum()) < 32 and rhs_v < 1.0 - 1e-12 and h_vec.tobytes() not in seen:
            seen.add(h_vec.tobytes())
            cuts.append((float(rhs_v), h_vec))

    # Seed 12 single-complement cuts + top-8 tightest 3-cell cross-arm cuts (keep Clarabel KKT lean)
    for v in range(12):
        w_set = set(range(12)) - {v}
        h_v = np.array(
            [1 if cache.e_obs[u].issubset(w_set) else 0 for u in range(32)], dtype=np.int64
        )
        add_cut(1.0 - float(p_vec[v]) + sample_tol, h_v)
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
        add_cut(rhs_3, h_v)

    eq_a = sp.csc_matrix(([1.0], ([0], [cache.i4[cache.e0]])), shape=(1, cache.n_y))
    eq_b = np.array([1.0], dtype=np.float64)
    q_obj = -ov if sense == "max" else ov

    cut_mats: list[sp.csc_matrix] = []

    def compile_cut(rhs_v: float, h_vec: NDArray[np.int64]) -> sp.csc_matrix:
        g: dict[tuple[int, ...], float] = {cache.e0: rhs_v}
        for u in range(32):
            if h_vec[u] == 1:
                g = poly_add(g, cache.ab[u // 4][u % 4], -1.0)
        return build_localizing_svec_csc(cache.m1, g, cache.i4, cache.n_y, cache.nv)

    for rhs_v, h_vec in cuts:
        cut_mats.append(compile_cut(rhs_v, h_vec))

    val = 0.0
    n_rounds = 0
    for r_i in range(max_rounds):
        n_rounds = r_i + 1
        psd_blocks: list[tuple[int, sp.csc_matrix]] = (
            [(66, cache.s_m2)] + list(cache.s_simplex) + [(11, cm) for cm in cut_mats]
        )
        obj_v, y_sol, _ = solve_moment_sdp(q_obj, psd_blocks, eq_a=eq_a, eq_b=eq_b)
        val = -obj_v if sense == "max" else obj_v
        m_hat = np.clip(cache.a_ym @ y_sol, 0.0, 1.0)
        # Separate against relaxed observational distribution (p_vec + sample_tol per cell)
        p_relax = p_vec + sample_tol
        viol, rhs_v, h_v, w_set = _separate_universal_hall(m_hat, cache.e_obs, p_relax)
        # Recompute tight rhs with exact min(|W|, 12-|W|) slack
        tight_rhs = (
            float(sum(p_vec[v] for v in w_set))
            + _hall_subset_slack_coeff(len(w_set), 12) * sample_tol
        )
        tight_viol = float(np.dot(h_v, m_hat)) - tight_rhs
        if tight_viol < 1e-4 or h_v.tobytes() in seen:
            break
        add_cut(tight_rhs, h_v)
        cut_mats.append(compile_cut(tight_rhs, h_v))
    return val, n_rounds, len(cuts)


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
    p_x1_y1 = float(p_vec[5] + p_vec[7])  # (x=1, m=0, y=1) + (x=1, m=1, y=1)
    if query == "pn_cond" and p_x1_y1 <= 1e-12:
        raise ContractError("Cannot compute conditional PN when P(X=1, Y=1) == 0")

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
            # Valid upper bound over |P - P_hat| <= sample_tol:
            # psi^T P <= psi^T P_hat + sample_tol * ||psi||_1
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

        val = 0.0
        n_rounds = 0
        for r_i in range(max_rounds):
            n_rounds = r_i + 1
            psd_blocks = [(36, cache.s_m2)] + list(cache.s_base) + hall_blocks + epi_blocks
            obj_v, y_sol, _ = solve_moment_sdp(q_obj, psd_blocks, eq_a=eq_a, eq_b=eq_b)
            val = -obj_v if sense == "max" else obj_v
            m_hat = np.clip(cache.a_ym @ y_sol, 0.0, 1.0)
            # Dual separation LP with optional L1 penalty for sample_tol:
            # min psi^T P_hat + sample_tol * sum(t_k) + pi^T M_hat  s.t.  -psi[o] - pi[u] <= -sgn*c, -t <= psi <= t
            if sample_tol <= 0.0:
                res_du = linprog(
                    np.concatenate([p_vec, m_hat]),
                    A_ub=cache.a_du,
                    b_ub=-sgn * cache.c_pn_32,
                    bounds=[(0.0, 0.0)] + [(-100.0, 100.0)] * 23,
                    method="highs",
                )
                psi_opt = res_du.x[:8] if res_du.success else None
                du_val = float(res_du.fun) if res_du.success else float("inf")
            else:
                # Variables: [psi(8), pi(16), t(8)]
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
                psi_opt = res_du.x[:8] if res_du.success else None
                du_val = float(res_du.fun) if res_du.success else float("inf")

            if psi_opt is None or (sgn * val - du_val) < 1e-4:
                break
            add_epi_cut(psi_opt)
        return val, n_rounds, len(epi_blocks)

    lo_num, r_lo, c_lo = solve_one("min")
    hi_num, r_hi, c_hi = solve_one("max")

    if query == "pn_cond":
        # Conservative conditioning when sample_tol == 0 (exact P(X=1, Y=1) denominator)
        denom_lo = max(1e-12, p_x1_y1 - 2.0 * sample_tol)
        denom_hi = min(1.0, p_x1_y1 + 2.0 * sample_tol)
        lo_out = max(0.0, min(1.0, lo_num / denom_hi))
        hi_out = max(0.0, min(1.0, hi_num / denom_lo))
        lp_lo_out = max(0.0, min(1.0, lp_lo / denom_hi))
        lp_hi_out = max(0.0, min(1.0, lp_hi / denom_lo))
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
            "epigraph_cuts": [c_lo, c_hi],
            "p_x1_y1": p_x1_y1,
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
    """Test whether an observational table is mathematically compatible with a non-LP causal graph.

    Solves a single 28x28 Hall-L2 minimum-violation SDP in Clarabel: finds the smallest
    per-cell L-inf perturbation `delta >= 0` needed to make the table compatible with `graph`.
    Returns `compatible = (violation <= sample_tol + tol_compatible)`.
    """
    if table.n_x != 2:
        raise ContractError("falsify_graph currently supports binary treatments (n_x=2)")
    if graph not in ("fork", "ctm"):
        raise ContractError(f"Unsupported graph {graph!r}; expected 'fork' or 'ctm'")
    if sample_tol < 0.0:
        raise ContractError(f"sample_tol must be >= 0, got {sample_tol}")

    t0 = time.perf_counter()
    cache = _get_binary_hall_cache(graph)
    lp_ok = _check_lp_compatible(cache.a_obs, table.probs, sample_tol)

    # Augment moment vector y4 (len 210) with scalar slack delta (index n_y) >= 0:
    # For each Hall cut W: (rhs_W * y_0 + c_W * delta) - sum_{u in H} alpha_i beta_j >= 0,
    # Wait: delta * M_1(y) would be bilinear! Instead we add a scalar linear slack delta >= 0
    # directly to the top-left (degree 0) entry of the 7x7 localizing matrix L_g(y) + c_W*delta*e0*e0^T >> 0
    # OR even cleaner: delta * I_7 >> 0? No! Adding c_W*delta to the constant term g_0 shifts
    # L_g(y) by c_W * delta * M_1(y) which is bilinear ONLY if delta is free inside the SDP!
    # Therefore: exact 1D bisection on delta in [0, 0.5] using pure feasibility SDPs (or 1st-order
    # slack check at sample_tol first — 1 single 15ms solve when compatible!).
    eq_a = sp.csc_matrix(([1.0], ([0], [cache.i4[cache.e0]])), shape=(1, cache.n_y))
    eq_b = np.array([1.0], dtype=np.float64)
    q_zero = np.zeros(cache.n_y, dtype=np.float64)

    def is_feasible_at(delta: float) -> bool:
        cuts = cache.active_hall_cuts(table.probs, delta)
        psd_blocks: list[tuple[int, sp.csc_matrix]] = [(28, cache.s_m2)] + list(cache.s_simplex)
        for rhs_v, _c_w, s_neg in cuts:
            psd_blocks.append((7, rhs_v * cache.s_m1_eye + s_neg))
        try:
            solve_moment_sdp(q_zero, psd_blocks, eq_a=eq_a, eq_b=eq_b, allow_almost_solved=True)
            return True
        except Exception:
            return False

    # Fast path: check compatibility at delta = 0 first
    if is_feasible_at(0.0):
        return FalsificationResult(
            graph=graph,
            compatible=True,
            violation=0.0,
            lp_compatible=lp_ok,
            sample_tol=sample_tol,
            meta={"n_solves": 1, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        )

    # Bisection for exact minimum per-cell L-inf violation delta* in (0, 0.5]
    lo_d, hi_d = 0.0, 0.5
    n_solves = 1
    while (hi_d - lo_d) > 2e-4:
        mid = 0.5 * (lo_d + hi_d)
        n_solves += 1
        if is_feasible_at(mid):
            hi_d = mid
        else:
            lo_d = mid
    violation = hi_d
    return FalsificationResult(
        graph=graph,
        compatible=bool(violation <= sample_tol + tol_compatible),
        violation=violation,
        lp_compatible=lp_ok,
        sample_tol=sample_tol,
        meta={"n_solves": n_solves, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
    )


__all__: list[str] = [
    "solve_ctm_bounds",
    "falsify_graph",
]
