"""Native Clarabel CSC Chebyshev Putinar-Lukacs SOS engine (zero CVXPY dependency).

Solves:
  - Single-shot bivariate Putinar-Lukacs SOS for Unanchored Rosenbaum Gamma over all
    Borel laws on [0, 1]^2 matching observed moments (or Moment-DRO Chebyshev bands)
    and all unknown anchors lambda > 0.
  - 1D fixed-anchor Lukacs SOS for Tan's Marginal Sensitivity Model (MSM).
  - Strict interior mode (`strict_eps > 0`) for exact rational Bareiss certificate extraction.
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass
from typing import Any

import clarabel as _clarabel_mod
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from .domain import (
    BoundResult,
    BoundSense,
    MomentSummary,
    SensitivityModel,
    validate_gamma,
    validate_positive_int,
)
from .exceptions import ContractError, SolverFailedError

# clarabel is a PyO3 Rust extension without shipped .pyi stubs.
clarabel: Any = _clarabel_mod

SQRT2 = math.sqrt(2.0)


def cheb_mul_pairs(a_k: int, b_k: int) -> list[tuple[int, float]]:
    """Product of two Chebyshev polynomials: T_a * T_b = 0.5*T_{a+b} + 0.5*T_{|a-b|}."""
    return [(a_k + b_k, 0.5), (abs(a_k - b_k), 0.5)]


def cheb_mul_weight(idx: int) -> list[tuple[int, float]]:
    """Multiply T_idx(u) by y(1-y) = (1 - u^2)/4 = (1/8)*T_0 - (1/8)*T_2."""
    out: dict[int, float] = {idx: 0.125}
    for k2, c2 in cheb_mul_pairs(idx, 2):
        out[k2] = out.get(k2, 0.0) - 0.125 * c2
    return [(k, v) for k, v in out.items() if abs(v) > 1e-15]


def svec_index(r: int, c: int) -> int:
    """Upper-triangular column-major index for Clarabel PSDTriangleConeT (0 <= r <= c)."""
    if r > c:
        r, c = c, r
    return c * (c + 1) // 2 + r


def unpack_svec_matrix(vec: NDArray[np.float64], start: int, dim: int) -> NDArray[np.float64]:
    """Unpack a Clarabel PSDTriangleConeT block back into a symmetric (dim, dim) matrix."""
    mat = np.zeros((dim, dim), dtype=np.float64)
    for c in range(dim):
        for r in range(c + 1):
            val = float(vec[start + svec_index(r, c)])
            if r == c:
                mat[r, r] = val
            else:
                mat[r, c] = mat[c, r] = val / SQRT2
    return mat


@dataclass(frozen=True)
class SOS2DBlockLayout:
    """Variable layout metadata for a 4-block bivariate Lukacs SOS polynomial."""

    dy_k: int
    dt_k: int
    blocks: tuple[tuple[int, int, tuple[tuple[int, int], ...]] | None, ...]
    cmap: dict[tuple[int, int], dict[int, float]]


@dataclass(frozen=True)
class SOS1DBlockLayout:
    """Variable layout metadata for a 2-block univariate Lukacs SOS polynomial."""

    dm: int
    even: bool
    blocks: tuple[tuple[int, int] | None, ...]
    cmap: dict[int, dict[int, float]]


@dataclass(frozen=True)
class RawSOSSolution:
    """Low-level solver output (on unit [0, 1] scale) used by both API and certificate generator."""

    unit_bound: float
    gamma_obj: float
    status: str
    build_sec: float
    solve_sec: float
    x: NDArray[np.float64]


class PutinarLukacsTemplate:
    """Precompiled Chebyshev Lukacs SOS template for unanchored Rosenbaum Gamma."""

    def __init__(self, dy_m: int, deg_lam: int = 4, moment_dro: bool = False) -> None:
        if dy_m < 1:
            raise ContractError(f"dy_m must be >= 1, got {dy_m}")
        if deg_lam < 1:
            raise ContractError(f"deg_lam must be >= 1, got {deg_lam}")
        self.dy_m = dy_m
        self.dy_sos = dy_m if (dy_m >= 2 and dy_m % 2 == 0) else max(dy_m + 1, 2)
        self.deg_lam = deg_lam
        self.dt = deg_lam + 1
        self.moment_dro = moment_dro

        idx = 0
        self.i_gamma = idx
        idx += 1

        n_ab = (dy_m + 1) * (self.dt + 1)
        if not moment_dro:
            self.i_a = idx
            idx += n_ab
            self.i_b = idx
            idx += n_ab
        else:
            self.i_a = -1
            self.i_b = -1

        self.i_c0 = idx
        idx += self.dt + 1
        self.i_c1 = idx
        idx += self.dt + 1

        self.psd_blocks: list[tuple[int, int]] = []
        self.nn_vars: list[int] = []
        self._g0_strict_blocks: list[tuple[int, int]] = []

        def alloc_sos2(dy_k: int, dt_k: int, mark_g0_strict: bool = False) -> SOS2DBlockLayout:
            nonlocal idx
            cmap: dict[tuple[int, int], dict[int, float]] = {}
            blk_meta: list[tuple[int, int, tuple[tuple[int, int], ...]] | None] = []

            def add_block(
                my: int, mt: int, wy_flag: bool, wt_flag: bool, is_g0: bool
            ) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
                nonlocal idx
                if my < 0 or mt < 0:
                    return None
                mon = tuple((i, j) for i in range(my + 1) for j in range(mt + 1))
                dim = len(mon)
                n_tri = dim * (dim + 1) // 2
                base = idx
                idx += n_tri
                if dim == 1:
                    self.nn_vars.append(base)
                else:
                    self.psd_blocks.append((base, dim))
                if is_g0 and mark_g0_strict:
                    self._g0_strict_blocks.append((base, dim))

                for r in range(dim):
                    y1, t1 = mon[r]
                    for c in range(r, dim):
                        y2, t2 = mon[c]
                        col = base + svec_index(r, c)
                        scale = 1.0 if r == c else SQRT2
                        yp = cheb_mul_pairs(y1, y2)
                        tp = cheb_mul_pairs(t1, t2)
                        if wy_flag:
                            yp_w: dict[int, float] = {}
                            for ky, vy in yp:
                                for kw, vw in cheb_mul_weight(ky):
                                    yp_w[kw] = yp_w.get(kw, 0.0) + vy * vw
                            yp = list(yp_w.items())
                        if wt_flag:
                            tp_w: dict[int, float] = {}
                            for kt, vt in tp:
                                for kw, vw in cheb_mul_weight(kt):
                                    tp_w[kw] = tp_w.get(kw, 0.0) + vt * vw
                            tp = list(tp_w.items())
                        for ky, vy in yp:
                            for kt, vt in tp:
                                val = scale * vy * vt
                                if abs(val) > 1e-15:
                                    d_entry = cmap.setdefault((ky, kt), {})
                                    d_entry[col] = d_entry.get(col, 0.0) + val
                return (base, dim, mon)

            blk_meta.append(add_block(dy_k // 2, dt_k // 2, False, False, True))
            blk_meta.append(
                add_block((dy_k - 2) // 2, dt_k // 2, True, False, False) if dy_k >= 2 else None
            )
            blk_meta.append(
                add_block(dy_k // 2, (dt_k - 2) // 2, False, True, False) if dt_k >= 2 else None
            )
            blk_meta.append(
                add_block((dy_k - 2) // 2, (dt_k - 2) // 2, True, True, False)
                if (dy_k >= 2 and dt_k >= 2)
                else None
            )
            return SOS2DBlockLayout(dy_k=dy_k, dt_k=dt_k, blocks=tuple(blk_meta), cmap=cmap)

        def alloc_sos1(dm: int, mark_g0_strict: bool = False) -> SOS1DBlockLayout:
            nonlocal idx
            cmap: dict[int, dict[int, float]] = {}
            blk_meta: list[tuple[int, int] | None] = []
            if dm % 2 == 0:
                ma = dm // 2
                mb = (dm - 2) // 2
                for bi, (m_dim, w_flag) in enumerate(((ma + 1, False), (mb + 1, True))):
                    if m_dim <= 0:
                        blk_meta.append(None)
                        continue
                    n_tri = m_dim * (m_dim + 1) // 2
                    base = idx
                    idx += n_tri
                    if m_dim == 1:
                        self.nn_vars.append(base)
                    else:
                        self.psd_blocks.append((base, m_dim))
                    if bi == 0 and mark_g0_strict:
                        self._g0_strict_blocks.append((base, m_dim))
                    blk_meta.append((base, m_dim))
                    for r in range(m_dim):
                        for c in range(r, m_dim):
                            col = base + svec_index(r, c)
                            scale = 1.0 if r == c else SQRT2
                            pairs = cheb_mul_pairs(r, c)
                            if w_flag:
                                pw: dict[int, float] = {}
                                for kk, vv in pairs:
                                    for kw, vw in cheb_mul_weight(kk):
                                        pw[kw] = pw.get(kw, 0.0) + vv * vw
                                pairs = list(pw.items())
                            for kk, vv in pairs:
                                val = scale * vv
                                if abs(val) > 1e-15:
                                    d_entry = cmap.setdefault(kk, {})
                                    d_entry[col] = d_entry.get(col, 0.0) + val
                return SOS1DBlockLayout(dm=dm, even=True, blocks=tuple(blk_meta), cmap=cmap)

            m_dim = (dm - 1) // 2 + 1
            for bi, sign_u in enumerate((+1.0, -1.0)):
                n_tri = m_dim * (m_dim + 1) // 2
                base = idx
                idx += n_tri
                if m_dim == 1:
                    self.nn_vars.append(base)
                else:
                    self.psd_blocks.append((base, m_dim))
                if bi == 0 and mark_g0_strict:
                    self._g0_strict_blocks.append((base, m_dim))
                blk_meta.append((base, m_dim))
                for r in range(m_dim):
                    for c in range(r, m_dim):
                        col = base + svec_index(r, c)
                        scale = 1.0 if r == c else SQRT2
                        for kk, vv in cheb_mul_pairs(r, c):
                            v0 = 0.5 * scale * vv
                            if abs(v0) > 1e-15:
                                d_entry = cmap.setdefault(kk, {})
                                d_entry[col] = d_entry.get(col, 0.0) + v0
                            for ku, vu in cheb_mul_pairs(kk, 1):
                                v1 = 0.5 * sign_u * scale * vv * vu
                                if abs(v1) > 1e-15:
                                    d_entry = cmap.setdefault(ku, {})
                                    d_entry[col] = d_entry.get(col, 0.0) + v1
            return SOS1DBlockLayout(dm=dm, even=False, blocks=tuple(blk_meta), cmap=cmap)

        self.s1p = alloc_sos2(self.dy_sos, self.deg_lam, False)
        self.s1m = alloc_sos2(self.dy_sos, self.deg_lam, False)
        self.s0p = alloc_sos2(self.dy_sos, self.deg_lam, False)
        self.s0m = alloc_sos2(self.dy_sos, self.deg_lam, False)
        self.r1 = alloc_sos2(self.dy_sos, self.dt, True)
        self.r2 = alloc_sos2(self.dy_sos, self.dt, True)
        self.r3 = alloc_sos2(self.dy_sos, self.dt, True)
        self.r4 = alloc_sos2(self.dy_sos, self.dt, True)
        self.rt = alloc_sos1(self.dt, True)
        if moment_dro:
            self.ap = [alloc_sos1(self.dt, False) for _ in range(dy_m + 1)]
            self.am = [alloc_sos1(self.dt, False) for _ in range(dy_m + 1)]
            self.bp = [alloc_sos1(self.dt, False) for _ in range(dy_m + 1)]
            self.bm = [alloc_sos1(self.dt, False) for _ in range(dy_m + 1)]
        else:
            self.ap = []
            self.am = []
            self.bp = []
            self.bm = []
        self.n_vars = idx

    def ab_col(self, base: int, iy: int, it: int) -> int:
        return base + iy * (self.dt + 1) + it

    def solve_raw(
        self,
        p0: float,
        p1: float,
        m0c: NDArray[np.float64],
        m1c: NDArray[np.float64],
        gamma_val: float,
        sense: BoundSense = "min",
        *,
        m0c_hi: NDArray[np.float64] | None = None,
        m1c_hi: NDArray[np.float64] | None = None,
        strict_eps: float = 0.0,
    ) -> RawSOSSolution:
        t_build0 = time.perf_counter()
        lam_lo = p1 / (gamma_val * p0)
        lam_hi = p1 / p0
        mid_l = 0.5 * (lam_lo + lam_hi)
        half_l = 0.5 * (lam_hi - lam_lo)
        sgn = 1.0 if sense == "max" else -1.0

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        b_list: list[float] = []
        row_idx = 0

        def add_eq(terms: dict[int, float], rhs: float) -> None:
            nonlocal row_idx
            for c_id, v in terms.items():
                if abs(v) > 1e-15:
                    rows.append(row_idx)
                    cols.append(c_id)
                    vals.append(v)
            b_list.append(rhs)
            row_idx += 1

        def acc(dst: dict[int, float], src: dict[int, float] | None, mult: float) -> None:
            if not src:
                return
            for c_id, v in src.items():
                dst[c_id] = dst.get(c_id, 0.0) + mult * v

        def mul_lam_into(
            dst: dict[int, float],
            s_map: dict[tuple[int, int], dict[int, float]],
            iy: int,
            it: int,
            factor: float,
        ) -> None:
            if it <= self.deg_lam:
                acc(dst, s_map.get((iy, it)), factor * mid_l)
            for k in (it - 1, it + 1):
                if 0 <= k <= self.deg_lam:
                    coeff_u = sum(vu for ku, vu in cheb_mul_pairs(k, 1) if ku == it)
                    if coeff_u != 0.0:
                        acc(dst, s_map.get((iy, k)), factor * half_l * coeff_u)

        for iy in range(self.dy_sos + 1):
            for it in range(self.dt + 1):
                yt = -0.5 * sgn if (iy in (0, 1) and it == 0) else 0.0

                t1: dict[int, float] = {}
                if iy == 0:
                    t1[self.i_c0 + it] = 1.0
                mul_lam_into(t1, self.s1p.cmap, iy, it, +1.0)
                mul_lam_into(t1, self.s1m.cmap, iy, it, -gamma_val)
                acc(t1, self.r1.cmap.get((iy, it)), -1.0)
                add_eq(t1, -yt)

                t2: dict[int, float] = {}
                if iy <= self.dy_m:
                    if self.moment_dro:
                        acc(t2, self.bp[iy].cmap.get(it), +1.0)
                        acc(t2, self.bm[iy].cmap.get(it), -1.0)
                    else:
                        t2[self.ab_col(self.i_b, iy, it)] = 1.0
                if it <= self.deg_lam:
                    acc(t2, self.s1p.cmap.get((iy, it)), -1.0)
                    acc(t2, self.s1m.cmap.get((iy, it)), +1.0)
                acc(t2, self.r2.cmap.get((iy, it)), -1.0)
                add_eq(t2, -yt)

                t3: dict[int, float] = {}
                if iy == 0:
                    t3[self.i_c1 + it] = 1.0
                if it <= self.deg_lam:
                    acc(t3, self.s0p.cmap.get((iy, it)), -1.0)
                    acc(t3, self.s0m.cmap.get((iy, it)), +1.0)
                acc(t3, self.r3.cmap.get((iy, it)), -1.0)
                add_eq(t3, +yt)

                t4: dict[int, float] = {}
                if iy <= self.dy_m:
                    if self.moment_dro:
                        acc(t4, self.ap[iy].cmap.get(it), +1.0)
                        acc(t4, self.am[iy].cmap.get(it), -1.0)
                    else:
                        t4[self.ab_col(self.i_a, iy, it)] = 1.0
                mul_lam_into(t4, self.s0p.cmap, iy, it, +1.0)
                mul_lam_into(t4, self.s0m.cmap, iy, it, -gamma_val)
                acc(t4, self.r4.cmap.get((iy, it)), -1.0)
                add_eq(t4, +yt)

        for it in range(self.dt + 1):
            t5: dict[int, float] = {}
            if it == 0:
                t5[self.i_gamma] = 1.0
            t5[self.i_c0 + it] = -p0
            t5[self.i_c1 + it] = -p1
            for r in range(self.dy_m + 1):
                if self.moment_dro:
                    assert m0c_hi is not None and m1c_hi is not None
                    acc(t5, self.ap[r].cmap.get(it), -float(m0c_hi[r]))
                    acc(t5, self.am[r].cmap.get(it), +float(m0c[r]))
                    acc(t5, self.bp[r].cmap.get(it), -float(m1c_hi[r]))
                    acc(t5, self.bm[r].cmap.get(it), +float(m1c[r]))
                else:
                    t5[self.ab_col(self.i_a, r, it)] = -float(m0c[r])
                    t5[self.ab_col(self.i_b, r, it)] = -float(m1c[r])
            acc(t5, self.rt.cmap.get(it), -1.0)
            add_eq(t5, 0.0)

        m_eq = row_idx
        cones: list[object] = [clarabel.ZeroConeT(m_eq)]
        strict_set = set(self._g0_strict_blocks) if strict_eps > 0.0 else set()

        if self.nn_vars:
            for c_id in self.nn_vars:
                rows.append(row_idx)
                cols.append(c_id)
                vals.append(-1.0)
                b_list.append(-strict_eps if (c_id, 1) in strict_set else 0.0)
                row_idx += 1
            cones.append(clarabel.NonnegativeConeT(len(self.nn_vars)))

        for base, dim in self.psd_blocks:
            n_tri = dim * (dim + 1) // 2
            is_strict = (base, dim) in strict_set
            diag_indices = {svec_index(k, k) for k in range(dim)} if is_strict else set()
            for k in range(n_tri):
                rows.append(row_idx)
                cols.append(base + k)
                vals.append(-1.0)
                b_list.append(-strict_eps if k in diag_indices else 0.0)
                row_idx += 1
            cones.append(clarabel.PSDTriangleConeT(dim))

        p_mat = sp.csc_matrix((self.n_vars, self.n_vars), dtype=np.float64)
        q_vec = np.zeros(self.n_vars, dtype=np.float64)
        q_vec[self.i_gamma] = 1.0
        a_mat = sp.csc_matrix((vals, (rows, cols)), shape=(row_idx, self.n_vars), dtype=np.float64)
        b_vec = np.array(b_list, dtype=np.float64)
        t_build = time.perf_counter() - t_build0

        t_solve0 = time.perf_counter()
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solver = clarabel.DefaultSolver(p_mat, q_vec, a_mat, b_vec, cones, settings)
        sol = solver.solve()
        t_solve = time.perf_counter() - t_solve0

        if sol.status != clarabel.SolverStatus.Solved:
            raise SolverFailedError(
                f"Clarabel failed on Putinar-Lukacs SOS (Gamma={gamma_val}, sense={sense}): status={sol.status}"
            )
        return RawSOSSolution(
            unit_bound=float(sgn * sol.obj_val),
            gamma_obj=float(sol.obj_val),
            status=str(sol.status),
            build_sec=t_build,
            solve_sec=t_solve,
            x=np.array(sol.x, dtype=np.float64),
        )


class MSMLukacsTemplate:
    """Precompiled 1D Chebyshev Lukacs SOS template for Tan's Marginal Sensitivity Model (MSM)."""

    def __init__(self, dy_m: int, moment_dro: bool = False) -> None:
        if dy_m < 1:
            raise ContractError(f"dy_m must be >= 1, got {dy_m}")
        self.dy_m = dy_m
        self.dy_sos = dy_m if (dy_m >= 2 and dy_m % 2 == 0) else max(dy_m + 1, 2)
        self.moment_dro = moment_dro

        idx = 0
        self.i_c0 = idx
        idx += 1
        self.i_c1 = idx
        idx += 1
        if moment_dro:
            self.i_ap = idx
            idx += dy_m + 1
            self.i_am = idx
            idx += dy_m + 1
            self.i_bp = idx
            idx += dy_m + 1
            self.i_bm = idx
            idx += dy_m + 1
            self.i_a = -1
            self.i_b = -1
        else:
            self.i_a = idx
            idx += dy_m + 1
            self.i_b = idx
            idx += dy_m + 1
            self.i_ap = self.i_am = self.i_bp = self.i_bm = -1

        self.psd_blocks: list[tuple[int, int]] = []
        self.nn_vars: list[int] = []
        if moment_dro:
            self.nn_vars.extend(range(self.i_ap, self.i_bm + dy_m + 1))

        def alloc_sos1_even(dm: int) -> dict[int, dict[int, float]]:
            nonlocal idx
            cmap: dict[int, dict[int, float]] = {}
            ma = dm // 2
            mb = (dm - 2) // 2
            for m_dim, w_flag in ((ma + 1, False), (mb + 1, True)):
                if m_dim <= 0:
                    continue
                n_tri = m_dim * (m_dim + 1) // 2
                base = idx
                idx += n_tri
                if m_dim == 1:
                    self.nn_vars.append(base)
                else:
                    self.psd_blocks.append((base, m_dim))
                for r in range(m_dim):
                    for c in range(r, m_dim):
                        col = base + svec_index(r, c)
                        scale = 1.0 if r == c else SQRT2
                        pairs = cheb_mul_pairs(r, c)
                        if w_flag:
                            pw: dict[int, float] = {}
                            for kk, vv in pairs:
                                for kw, vw in cheb_mul_weight(kk):
                                    pw[kw] = pw.get(kw, 0.0) + vv * vw
                            pairs = list(pw.items())
                        for kk, vv in pairs:
                            val = scale * vv
                            if abs(val) > 1e-15:
                                d_entry = cmap.setdefault(kk, {})
                                d_entry[col] = d_entry.get(col, 0.0) + val
            return cmap

        self.s1p = alloc_sos1_even(self.dy_sos)
        self.s1m = alloc_sos1_even(self.dy_sos)
        self.s0p = alloc_sos1_even(self.dy_sos)
        self.s0m = alloc_sos1_even(self.dy_sos)
        self.r1 = alloc_sos1_even(self.dy_sos)
        self.r2 = alloc_sos1_even(self.dy_sos)
        self.r3 = alloc_sos1_even(self.dy_sos)
        self.r4 = alloc_sos1_even(self.dy_sos)
        self.n_vars = idx

    def solve_raw(
        self,
        p0: float,
        p1: float,
        m0c: NDArray[np.float64],
        m1c: NDArray[np.float64],
        gamma_val: float,
        sense: BoundSense = "min",
        *,
        m0c_hi: NDArray[np.float64] | None = None,
        m1c_hi: NDArray[np.float64] | None = None,
    ) -> RawSOSSolution:
        t_build0 = time.perf_counter()
        # MSM fixed anchor: lam_lo * mu0 <= mu1 <= lam_hi * mu0
        lam_lo = p1 / (gamma_val * p0)
        lam_hi = gamma_val * p1 / p0
        sgn = 1.0 if sense == "max" else -1.0

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        b_list: list[float] = []
        row_idx = 0

        def add_eq(terms: dict[int, float], rhs: float) -> None:
            nonlocal row_idx
            for c_id, v in terms.items():
                if abs(v) > 1e-15:
                    rows.append(row_idx)
                    cols.append(c_id)
                    vals.append(v)
            b_list.append(rhs)
            row_idx += 1

        def acc(dst: dict[int, float], src: dict[int, float] | None, mult: float) -> None:
            if not src:
                return
            for c_id, v in src.items():
                dst[c_id] = dst.get(c_id, 0.0) + mult * v

        for iy in range(self.dy_sos + 1):
            yt = -0.5 * sgn if iy in (0, 1) else 0.0

            # c0 + yt + lam_lo * s1p - lam_hi * s1m == r1
            t1: dict[int, float] = {}
            if iy == 0:
                t1[self.i_c0] = 1.0
            acc(t1, self.s1p.get(iy), +lam_lo)
            acc(t1, self.s1m.get(iy), -lam_hi)
            acc(t1, self.r1.get(iy), -1.0)
            add_eq(t1, -yt)

            # b[iy] + yt - s1p + s1m == r2
            t2: dict[int, float] = {}
            if iy <= self.dy_m:
                if self.moment_dro:
                    t2[self.i_bp + iy] = 1.0
                    t2[self.i_bm + iy] = -1.0
                else:
                    t2[self.i_b + iy] = 1.0
            acc(t2, self.s1p.get(iy), -1.0)
            acc(t2, self.s1m.get(iy), +1.0)
            acc(t2, self.r2.get(iy), -1.0)
            add_eq(t2, -yt)

            # c1 - yt - s0p + s0m == r3
            t3: dict[int, float] = {}
            if iy == 0:
                t3[self.i_c1] = 1.0
            acc(t3, self.s0p.get(iy), -1.0)
            acc(t3, self.s0m.get(iy), +1.0)
            acc(t3, self.r3.get(iy), -1.0)
            add_eq(t3, +yt)

            # a[iy] - yt + lam_lo * s0p - lam_hi * s0m == r4
            t4: dict[int, float] = {}
            if iy <= self.dy_m:
                if self.moment_dro:
                    t4[self.i_ap + iy] = 1.0
                    t4[self.i_am + iy] = -1.0
                else:
                    t4[self.i_a + iy] = 1.0
            acc(t4, self.s0p.get(iy), +lam_lo)
            acc(t4, self.s0m.get(iy), -lam_hi)
            acc(t4, self.r4.get(iy), -1.0)
            add_eq(t4, +yt)

        m_eq = row_idx
        cones: list[object] = [clarabel.ZeroConeT(m_eq)]

        if self.nn_vars:
            for c_id in self.nn_vars:
                rows.append(row_idx)
                cols.append(c_id)
                vals.append(-1.0)
                b_list.append(0.0)
                row_idx += 1
            cones.append(clarabel.NonnegativeConeT(len(self.nn_vars)))

        for base, dim in self.psd_blocks:
            n_tri = dim * (dim + 1) // 2
            for k in range(n_tri):
                rows.append(row_idx)
                cols.append(base + k)
                vals.append(-1.0)
                b_list.append(0.0)
                row_idx += 1
            cones.append(clarabel.PSDTriangleConeT(dim))

        p_mat = sp.csc_matrix((self.n_vars, self.n_vars), dtype=np.float64)
        q_vec = np.zeros(self.n_vars, dtype=np.float64)
        q_vec[self.i_c0] = p0
        q_vec[self.i_c1] = p1
        for r in range(self.dy_m + 1):
            if self.moment_dro:
                assert m0c_hi is not None and m1c_hi is not None
                q_vec[self.i_ap + r] = float(m0c_hi[r])
                q_vec[self.i_am + r] = -float(m0c[r])
                q_vec[self.i_bp + r] = float(m1c_hi[r])
                q_vec[self.i_bm + r] = -float(m1c[r])
            else:
                q_vec[self.i_a + r] = float(m0c[r])
                q_vec[self.i_b + r] = float(m1c[r])

        a_mat = sp.csc_matrix((vals, (rows, cols)), shape=(row_idx, self.n_vars), dtype=np.float64)
        b_vec = np.array(b_list, dtype=np.float64)
        t_build = time.perf_counter() - t_build0

        t_solve0 = time.perf_counter()
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solver = clarabel.DefaultSolver(p_mat, q_vec, a_mat, b_vec, cones, settings)
        sol = solver.solve()
        t_solve = time.perf_counter() - t_solve0

        if sol.status != clarabel.SolverStatus.Solved:
            raise SolverFailedError(
                f"Clarabel failed on MSM Lukacs SOS (Gamma={gamma_val}, sense={sense}): status={sol.status}"
            )
        return RawSOSSolution(
            unit_bound=float(sgn * sol.obj_val),
            gamma_obj=float(sol.obj_val),
            status=str(sol.status),
            build_sec=t_build,
            solve_sec=t_solve,
            x=np.array(sol.x, dtype=np.float64),
        )


@functools.lru_cache(maxsize=32)
def get_rosenbaum_template(dy_m: int, deg_lam: int, moment_dro: bool) -> PutinarLukacsTemplate:
    return PutinarLukacsTemplate(dy_m=dy_m, deg_lam=deg_lam, moment_dro=moment_dro)


@functools.lru_cache(maxsize=32)
def get_msm_template(dy_m: int, moment_dro: bool) -> MSMLukacsTemplate:
    return MSMLukacsTemplate(dy_m=dy_m, moment_dro=moment_dro)


def solve_sos_bounds(
    summary: MomentSummary,
    gamma: float,
    *,
    model: SensitivityModel = "rosenbaum",
    deg_lam: int = 4,
) -> BoundResult:
    """Solve certified moment sensitivity bounds for MomentSummary via native Clarabel SOS."""
    g_val = validate_gamma(gamma)
    if model not in ("rosenbaum", "msm"):
        raise ContractError(f"Unsupported model {model!r}; expected 'rosenbaum' or 'msm'")
    deg_lam_i = validate_positive_int(deg_lam, "deg_lam", min_value=1)
    mb = summary.manski_bounds
    span = summary.span

    if g_val == 1.0 and not summary.is_dro:
        ate = summary.naive_ate
        return BoundResult(
            gamma=1.0,
            model=model,
            engine="analytic_gamma1",
            lower=ate,
            upper=ate,
            naive_ate=ate,
            manski_lower=mb[0],
            manski_upper=mb[1],
            meta={"degree": summary.degree, "moment_dro": False},
        )

    if model == "rosenbaum":
        tpl = get_rosenbaum_template(summary.degree, deg_lam_i, summary.is_dro)
        m0_in = summary.m0_cheb_lo if summary.is_dro else summary.m0_cheb
        m1_in = summary.m1_cheb_lo if summary.is_dro else summary.m1_cheb
        assert m0_in is not None and m1_in is not None
        sol_lo = tpl.solve_raw(
            summary.p0,
            summary.p1,
            m0_in,
            m1_in,
            g_val,
            "min",
            m0c_hi=summary.m0_cheb_hi,
            m1c_hi=summary.m1_cheb_hi,
        )
        sol_hi = tpl.solve_raw(
            summary.p0,
            summary.p1,
            m0_in,
            m1_in,
            g_val,
            "max",
            m0c_hi=summary.m0_cheb_hi,
            m1c_hi=summary.m1_cheb_hi,
        )
        engine_name = "putinar_lukacs_sos_dro" if summary.is_dro else "putinar_lukacs_sos"
        meta = {
            "degree": summary.degree,
            "deg_lam": deg_lam_i,
            "moment_dro": summary.is_dro,
            "build_ms": round((sol_lo.build_sec + sol_hi.build_sec) * 1000.0, 2),
            "solve_ms": round((sol_lo.solve_sec + sol_hi.solve_sec) * 1000.0, 2),
        }
    elif model == "msm":
        tpl_m = get_msm_template(summary.degree, summary.is_dro)
        m0_in = summary.m0_cheb_lo if summary.is_dro else summary.m0_cheb
        m1_in = summary.m1_cheb_lo if summary.is_dro else summary.m1_cheb
        assert m0_in is not None and m1_in is not None
        sol_lo = tpl_m.solve_raw(
            summary.p0,
            summary.p1,
            m0_in,
            m1_in,
            g_val,
            "min",
            m0c_hi=summary.m0_cheb_hi,
            m1c_hi=summary.m1_cheb_hi,
        )
        sol_hi = tpl_m.solve_raw(
            summary.p0,
            summary.p1,
            m0_in,
            m1_in,
            g_val,
            "max",
            m0c_hi=summary.m0_cheb_hi,
            m1c_hi=summary.m1_cheb_hi,
        )
        engine_name = "msm_lukacs_sos_dro" if summary.is_dro else "msm_lukacs_sos"
        meta = {
            "degree": summary.degree,
            "moment_dro": summary.is_dro,
            "build_ms": round((sol_lo.build_sec + sol_hi.build_sec) * 1000.0, 2),
            "solve_ms": round((sol_lo.solve_sec + sol_hi.solve_sec) * 1000.0, 2),
        }
    else:
        raise ContractError(f"Unsupported model {model!r}; expected 'rosenbaum' or 'msm'")

    return BoundResult(
        gamma=g_val,
        model=model,
        engine=engine_name,
        lower=span * sol_lo.unit_bound,
        upper=span * sol_hi.unit_bound,
        naive_ate=summary.naive_ate,
        manski_lower=mb[0],
        manski_upper=mb[1],
        meta=meta,
    )
