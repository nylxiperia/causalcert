"""Zero-floating-point rational Chebyshev Putinar-Lukacs certificate generator.

Verification lives in the standalone stdlib-only module `causalcert.verify_cert` and is
re-exported here for convenience.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction
from typing import Any

import numpy as np

from .domain import BoundSense, MomentSummary, validate_gamma, validate_positive_int
from .exceptions import CertificationError, ContractError
from .sos_clarabel import (
    PutinarLukacsTemplate,
    SOS2DBlockLayout,
    get_rosenbaum_template,
    unpack_svec_matrix,
)
from .verify_cert import (
    _cheb_mul_pairs_rat,
    _eval_cheb_1d_even_block,
    _eval_cheb_2d_block,
    _frac_str,
    bareiss_check_exact_pd,
    cheb_weighted_to_unit_monomials_rat,
    validate_hausdorff_moments_rat,
    verify_certificate,
    verify_certificate_file,
)


def _exact_or_clean_fraction(val: float, max_den: int = 10**9, rel_tol: float = 1e-13) -> Fraction:
    """Convert float to a compact rational ONLY if exact within `rel_tol`; otherwise exact IEEE Fraction."""
    exact = Fraction(float(val))
    compact = exact.limit_denominator(max_den)
    if abs(float(compact) - float(val)) <= rel_tol * max(abs(float(val)), 1e-300):
        return compact
    return exact


def _round_psd_factors(
    mat: np.ndarray, den: int, eig_tol: float = 1e-10
) -> tuple[list[list[Any]], list[list[Fraction]]]:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    dim = sym.shape[0]
    out_json: list[list[Any]] = []
    recon = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
    for val, vec in zip(eigvals, eigvecs.T, strict=True):
        if float(val) <= eig_tol:
            continue
        w_r = Fraction(max(1, round(float(val) * den)), den)
        u_r = [Fraction(round(float(x) * den), den) for x in vec]
        out_json.append([_frac_str(w_r), [_frac_str(x) for x in u_r]])
        for r in range(dim):
            for c in range(dim):
                recon[r][c] += w_r * u_r[r] * u_r[c]
    return out_json, recon


def _absorb_cheb_2d_residual(
    g0_r: list[list[Fraction]],
    mon0: list[tuple[int, int]],
    diff: list[list[Fraction]],
    dy_sos: int,
    dt: int,
) -> None:
    """Exact top-down triangular absorption of Chebyshev residual into G0."""
    mon_to_idx = {m: i for i, m in enumerate(mon0)}
    rem = [[diff[iy][it] for it in range(dt + 1)] for iy in range(dy_sos + 1)]
    for iy in range(dy_sos, -1, -1):
        y1 = iy // 2
        y2 = iy - y1
        for it in range(dt, -1, -1):
            d_val = rem[iy][it]
            if d_val == 0:
                continue
            t1 = it // 2
            t2 = it - t1
            r = mon_to_idx[(y1, t1)]
            c = mon_to_idx[(y2, t2)]
            mult = Fraction(1) if r == c else Fraction(2)
            yp = _cheb_mul_pairs_rat(y1, y2)
            tp = _cheb_mul_pairs_rat(t1, t2)
            lead_y = sum((v for k, v in yp if k == iy), Fraction(0))
            lead_t = sum((v for k, v in tp if k == it), Fraction(0))
            delta = d_val / (mult * lead_y * lead_t)
            if r == c:
                g0_r[r][r] += delta
            else:
                g0_r[r][c] += delta
                g0_r[c][r] += delta
            for ky, vy in yp:
                for kt, vt in tp:
                    rem[ky][kt] -= mult * delta * vy * vt


def _absorb_cheb_1d_residual(
    ga_r: list[list[Fraction]],
    diff: list[Fraction],
    dt: int,
) -> None:
    """Exact top-down triangular absorption of univariate Chebyshev residual into Ga."""
    rem = list(diff)
    for it in range(dt, -1, -1):
        d_val = rem[it]
        if d_val == 0:
            continue
        t1 = it // 2
        t2 = it - t1
        mult = Fraction(1) if t1 == t2 else Fraction(2)
        tp = _cheb_mul_pairs_rat(t1, t2)
        lead_t = sum((v for k, v in tp if k == it), Fraction(0))
        delta = d_val / (mult * lead_t)
        if t1 == t2:
            ga_r[t1][t1] += delta
        else:
            ga_r[t1][t2] += delta
            ga_r[t2][t1] += delta
        for kt, vt in tp:
            rem[kt] -= mult * delta * vt


def generate_certificate(
    summary: MomentSummary,
    gamma: float,
    *,
    sense: BoundSense = "min",
    deg_lam: int = 3,
    strict_eps: float = 5e-4,
    margin: float = 2e-4,
    denominator: int = 10_000_000,
) -> dict[str, Any]:
    """Generate and independently verify a zero-float rational Bareiss certificate for MomentSummary.

    Preserves exact input values (never silently distorts tiny scales like `bounds=(0, 6e-10)`)
    and verifies exact rational Hausdorff moment feasibility before returning.
    """
    g_val = validate_gamma(gamma)
    if g_val <= 1.0:
        raise ContractError(
            "Exact SOS certificate requires gamma > 1.0 (at gamma=1.0 the bound is analytic)"
        )
    if summary.is_dro:
        raise ContractError(
            "Rational Bareiss certificate generation currently supports point-moment summaries only"
        )
    if sense not in ("min", "max"):
        raise ContractError(f"sense must be 'min' or 'max', got {sense!r}")
    deg_lam_i = validate_positive_int(deg_lam, "deg_lam", min_value=1)
    if (deg_lam_i + 1) % 2 != 0:
        raise ContractError(f"Certificate generation requires odd deg_lam >= 1, got {deg_lam_i}")
    den_i = validate_positive_int(denominator, "denominator", min_value=1000)

    t0 = time.perf_counter()

    # Preserve exact input semantics (zero silent scale distortion!)
    p0_r = _exact_or_clean_fraction(summary.p0)
    p1_r = Fraction(1) - p0_r
    g_r = _exact_or_clean_fraction(g_val)
    lo_b = _exact_or_clean_fraction(summary.bounds[0])
    hi_b = _exact_or_clean_fraction(summary.bounds[1])
    if lo_b >= hi_b:
        raise CertificationError("Rationalized bounds violate low < high")

    dy_m = summary.degree
    m0_r = [p0_r] + [
        _exact_or_clean_fraction(float(summary.m0_cheb[r])) for r in range(1, dy_m + 1)
    ]
    m1_r = [p1_r] + [
        _exact_or_clean_fraction(float(summary.m1_cheb[r])) for r in range(1, dy_m + 1)
    ]

    # Verify exact rational moment feasibility BEFORE solving/certifying
    validate_hausdorff_moments_rat(cheb_weighted_to_unit_monomials_rat(m0_r, p0_r), "m0_cheb_rat")
    validate_hausdorff_moments_rat(cheb_weighted_to_unit_monomials_rat(m1_r, p1_r), "m1_cheb_rat")

    tpl: PutinarLukacsTemplate = get_rosenbaum_template(dy_m, deg_lam_i, False)
    sol = tpl.solve_raw(
        float(p0_r),
        float(p1_r),
        np.array([float(v) for v in m0_r], dtype=np.float64),
        np.array([float(v) for v in m1_r], dtype=np.float64),
        float(g_r),
        sense,
        strict_eps=strict_eps,
    )
    x = sol.x
    dy_sos = tpl.dy_sos
    dt = tpl.dt
    sgn = Fraction(1) if sense == "max" else Fraction(-1)

    def r_frac(v: float) -> Fraction:
        return Fraction(round(float(v) * den_i), den_i)

    a_r = [
        [r_frac(x[tpl.ab_col(tpl.i_a, iy, it)]) for it in range(dt + 1)] for iy in range(dy_m + 1)
    ]
    b_r = [
        [r_frac(x[tpl.ab_col(tpl.i_b, iy, it)]) for it in range(dt + 1)] for iy in range(dy_m + 1)
    ]
    c0_r = [r_frac(x[tpl.i_c0 + it]) for it in range(dt + 1)]
    c1_r = [r_frac(x[tpl.i_c1 + it]) for it in range(dt + 1)]

    flags = ((False, False), (True, False), (False, True), (True, True))

    def extract_2d(
        layout: SOS2DBlockLayout, keep_g0_matrix: bool
    ) -> tuple[list[list[Fraction]], list[Any], list[list[Fraction]] | None]:
        poly = [[Fraction(0) for _ in range(layout.dt_k + 1)] for _ in range(layout.dy_k + 1)]
        out_facs: list[Any] = []
        g0_mat_r: list[list[Fraction]] | None = None
        for bi, blk in enumerate(layout.blocks):
            if blk is None:
                out_facs.append([])
                continue
            base, dim, mon_t = blk
            mon = list(mon_t)
            mat_np = unpack_svec_matrix(x, base, dim)
            if bi == 0 and keep_g0_matrix:
                g0_mat_r = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
                for r in range(dim):
                    for c in range(r, dim):
                        v_r = r_frac(float(mat_np[r, c]))
                        g0_mat_r[r][c] = g0_mat_r[c][r] = v_r
                mat_use = g0_mat_r
                out_facs.append(None)
            else:
                facs_j, mat_use = _round_psd_factors(mat_np, den_i)
                out_facs.append(facs_j)
            _eval_cheb_2d_block(mat_use, mon, flags[bi][0], flags[bi][1], poly)
        return poly, out_facs, g0_mat_r

    s1p_p, s1p_j, _ = extract_2d(tpl.s1p, False)
    s1m_p, s1m_j, _ = extract_2d(tpl.s1m, False)
    s0p_p, s0p_j, _ = extract_2d(tpl.s0p, False)
    s0m_p, s0m_j, _ = extract_2d(tpl.s0m, False)

    lam_lo_r = p1_r / (g_r * p0_r)
    lam_hi_r = p1_r / p0_r
    mid_l_r = (lam_lo_r + lam_hi_r) / 2
    half_l_r = (lam_hi_r - lam_lo_r) / 2

    def ml_r(s_poly: list[list[Fraction]], iy: int, it: int) -> Fraction:
        acc = Fraction(0)
        if it <= deg_lam_i:
            acc += mid_l_r * s_poly[iy][it]
        for k in (it - 1, it + 1):
            if 0 <= k <= deg_lam_i:
                cu = sum((vu for ku, vu in _cheb_mul_pairs_rat(k, 1) if ku == it), Fraction(0))
                if cu != 0:
                    acc += half_l_r * cu * s_poly[iy][k]
        return acc

    targs_2d = [[[Fraction(0) for _ in range(dt + 1)] for _ in range(dy_sos + 1)] for _ in range(4)]
    for iy in range(dy_sos + 1):
        for it in range(dt + 1):
            yt = -Fraction(1, 2) * sgn if (iy in (0, 1) and it == 0) else Fraction(0)
            c0t = c0_r[it] if iy == 0 else Fraction(0)
            c1t = c1_r[it] if iy == 0 else Fraction(0)
            ai = a_r[iy][it] if iy <= dy_m else Fraction(0)
            bi = b_r[iy][it] if iy <= dy_m else Fraction(0)
            v1p = s1p_p[iy][it] if it <= deg_lam_i else Fraction(0)
            v1m = s1m_p[iy][it] if it <= deg_lam_i else Fraction(0)
            v0p = s0p_p[iy][it] if it <= deg_lam_i else Fraction(0)
            v0m = s0m_p[iy][it] if it <= deg_lam_i else Fraction(0)
            targs_2d[0][iy][it] = c0t + yt + ml_r(s1p_p, iy, it) - g_r * ml_r(s1m_p, iy, it)
            targs_2d[1][iy][it] = bi + yt - v1p + v1m
            targs_2d[2][iy][it] = c1t - yt - v0p + v0m
            targs_2d[3][iy][it] = ai - yt + ml_r(s0p_p, iy, it) - g_r * ml_r(s0m_p, iy, it)

    res_certs: list[dict[str, Any]] = []
    for idx_r, layout in enumerate((tpl.r1, tpl.r2, tpl.r3, tpl.r4)):
        cur_p, facs_j, g0_r = extract_2d(layout, True)
        assert g0_r is not None and layout.blocks[0] is not None
        mon0 = list(layout.blocks[0][2])
        diff = [
            [targs_2d[idx_r][iy][it] - cur_p[iy][it] for it in range(dt + 1)]
            for iy in range(dy_sos + 1)
        ]
        _absorb_cheb_2d_residual(g0_r, mon0, diff, dy_sos, dt)
        ok, ks = bareiss_check_exact_pd(g0_r)
        if not (ok and ks == len(mon0)):
            raise CertificationError(
                f"2D residual {idx_r} failed Bareiss PD after rational absorption ({ks}/{len(mon0)}). "
                "Try increasing strict_eps or denominator."
            )
        res_certs.append(
            {
                "G0_upper": [
                    [_frac_str(g0_r[r][c]) for c in range(r, len(mon0))] for r in range(len(mon0))
                ],
                "G1_factors": facs_j[1],
                "G2_factors": facs_j[2],
                "G3_factors": facs_j[3],
            }
        )

    if sense == "min":
        unit_bound_r = Fraction(math.floor((sol.unit_bound - margin) * 100_000), 100_000)
    else:
        unit_bound_r = Fraction(math.ceil((sol.unit_bound + margin) * 100_000), 100_000)
    gamma_top_r = sgn * unit_bound_r
    ate_bound_r = (hi_b - lo_b) * unit_bound_r

    blk_a = tpl.rt.blocks[0]
    blk_b = tpl.rt.blocks[1]
    assert blk_a is not None and blk_b is not None
    ga_np = unpack_svec_matrix(x, blk_a[0], blk_a[1])
    gb_np = unpack_svec_matrix(x, blk_b[0], blk_b[1])
    ma = blk_a[1]
    ga_r = [[Fraction(0) for _ in range(ma)] for _ in range(ma)]
    for r in range(ma):
        for c in range(r, ma):
            v_r = r_frac(float(ga_np[r, c]))
            ga_r[r][c] = ga_r[c][r] = v_r
    gb_facs, gb_r = _round_psd_factors(gb_np, den_i)

    cur_top = [Fraction(0) for _ in range(dt + 1)]
    _eval_cheb_1d_even_block(ga_r, False, cur_top)
    _eval_cheb_1d_even_block(gb_r, True, cur_top)

    diff_top: list[Fraction] = []
    for it in range(dt + 1):
        gt = gamma_top_r if it == 0 else Fraction(0)
        rh = (
            c0_r[it] * p0_r
            + c1_r[it] * p1_r
            + sum(
                (a_r[r][it] * m0_r[r] + b_r[r][it] * m1_r[r] for r in range(dy_m + 1)),
                Fraction(0),
            )
        )
        diff_top.append((gt - rh) - cur_top[it])

    _absorb_cheb_1d_residual(ga_r, diff_top, dt)
    ok_t, ks_t = bareiss_check_exact_pd(ga_r)
    if not (ok_t and ks_t == ma):
        raise CertificationError(
            f"Top 1D residual failed Bareiss PD after rational absorption ({ks_t}/{ma}). "
            "Try increasing strict_eps or margin."
        )

    cert: dict[str, Any] = {
        "certificate_type": "continuous_rosenbaum_chebyshev_sos_v1",
        "sense": sense,
        "p0_rat": _frac_str(p0_r),
        "p1_rat": _frac_str(p1_r),
        "gamma_rat": _frac_str(g_r),
        "bounds_low_rat": _frac_str(lo_b),
        "bounds_high_rat": _frac_str(hi_b),
        "m0_cheb_rat": [_frac_str(v) for v in m0_r],
        "m1_cheb_rat": [_frac_str(v) for v in m1_r],
        "deg_y_moments": dy_m,
        "deg_y_sos": dy_sos,
        "deg_lam": deg_lam_i,
        "certified_unit_bound_rat": _frac_str(unit_bound_r),
        "certified_ate_bound_rat": _frac_str(ate_bound_r),
        "certified_ate_bound_float": float(ate_bound_r),
        "a_rat": [[_frac_str(v) for v in row] for row in a_r],
        "b_rat": [[_frac_str(v) for v in row] for row in b_r],
        "c0_rat": [_frac_str(v) for v in c0_r],
        "c1_rat": [_frac_str(v) for v in c1_r],
        "multipliers": {"s1p": s1p_j, "s1m": s1m_j, "s0p": s0p_j, "s0m": s0m_j},
        "residuals_2d": res_certs,
        "top_1d": {
            "Ga_upper": [[_frac_str(ga_r[r][c]) for c in range(r, ma)] for r in range(ma)],
            "Gb_factors": gb_facs,
        },
        "gen_sec": round(time.perf_counter() - t0, 4),
    }

    verify_certificate(
        cert,
        expected_problem={
            "sense": sense,
            "p0_rat": p0_r,
            "p1_rat": p1_r,
            "gamma_rat": g_r,
            "bounds_low_rat": lo_b,
            "bounds_high_rat": hi_b,
            "m0_cheb_rat": m0_r,
            "m1_cheb_rat": m1_r,
        },
    )
    return cert


__all__ = [
    "bareiss_check_exact_pd",
    "generate_certificate",
    "verify_certificate",
    "verify_certificate_file",
]
