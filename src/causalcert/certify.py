"""Zero-floating-point rational Chebyshev Putinar-Lukacs certificate generation and verification.

The verifier `verify_certificate` uses ONLY Python standard-library exact rational/integer
arithmetic (no NumPy, no Clarabel, no floating-point trust, safe under `python -O`).
"""

from __future__ import annotations

import json
import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .domain import BoundSense, MomentSummary, validate_gamma
from .exceptions import CertificationError, ContractError
from .sos_clarabel import (
    PutinarLukacsTemplate,
    SOS2DBlockLayout,
    get_rosenbaum_template,
    unpack_svec_matrix,
)

# ==============================================================================
# Pure-stdlib Exact Chebyshev & Bareiss Helpers (zero third-party dependency)
# ==============================================================================


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise CertificationError(msg)


def _frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def _parse_frac(s: Any, field_name: str) -> Fraction:
    if not isinstance(s, str):
        raise CertificationError(f"{field_name}: expected rational string, got {type(s).__name__}")
    try:
        return Fraction(s)
    except Exception as exc:  # pragma: no cover - defensive parse guard
        raise CertificationError(f"{field_name}: invalid rational string {s!r}") from exc


def _cheb_mul_pairs_rat(a_k: int, b_k: int) -> list[tuple[int, Fraction]]:
    half = Fraction(1, 2)
    return [(a_k + b_k, half), (abs(a_k - b_k), half)]


def _cheb_mul_weight_rat(idx: int) -> list[tuple[int, Fraction]]:
    # y(1 - y) = (1 - u^2)/4 = (1/8) T_0 - (1/8) T_2
    eighth = Fraction(1, 8)
    out: dict[int, Fraction] = {idx: eighth}
    for k2, c2 in _cheb_mul_pairs_rat(idx, 2):
        out[k2] = out.get(k2, Fraction(0)) - eighth * c2
    return [(k, v) for k, v in out.items() if v != 0]


def bareiss_check_exact_pd(mat: list[list[Fraction]]) -> tuple[bool, int]:
    """Exact integer Bareiss Sylvester leading principal minors check (mat >> 0)."""
    n = len(mat)
    if n == 0:
        return False, 0
    for row in mat:
        if len(row) != n:
            return False, 0
    for r in range(n):
        for c in range(r + 1, n):
            if mat[r][c] != mat[c][r]:
                return False, 0

    lcm_d = 1
    for r in range(n):
        for c in range(n):
            d = mat[r][c].denominator
            lcm_d = (lcm_d * d) // math.gcd(lcm_d, d)

    a = [[int(mat[r][c] * lcm_d) for c in range(n)] for r in range(n)]
    prev_pivot = 1
    for k in range(n):
        piv = a[k][k]
        if piv <= 0:
            return False, k
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = a[i][j] * piv - a[i][k] * a[k][j]
                if num % prev_pivot != 0:
                    raise CertificationError(
                        "Exact Bareiss division failed (internal integrity error)"
                    )
                a[i][j] = num // prev_pivot
        prev_pivot = piv
    return True, n


def _unpack_upper_rat(upper: Any, dim: int, label: str) -> list[list[Fraction]]:
    _require(isinstance(upper, list) and len(upper) == dim, f"{label}: expected {dim} upper rows")
    mat = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
    for r in range(dim):
        row = upper[r]
        _require(
            isinstance(row, list) and len(row) == dim - r,
            f"{label}: row {r} expected length {dim - r}",
        )
        for off, entry in enumerate(row):
            val = _parse_frac(entry, f"{label}[{r}][{off}]")
            c = r + off
            mat[r][c] = mat[c][r] = val
    return mat


def _reconstruct_psd_from_factors(factors: Any, dim: int, label: str) -> list[list[Fraction]]:
    _require(isinstance(factors, list), f"{label}: factors must be a list")
    mat = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
    for idx, item in enumerate(factors):
        _require(
            isinstance(item, list) and len(item) == 2,
            f"{label}[{idx}]: expected [weight, vector] pair",
        )
        w = _parse_frac(item[0], f"{label}[{idx}].weight")
        _require(w >= 0, f"{label}[{idx}]: PSD factor weight must be >= 0, got {w}")
        vec_raw = item[1]
        _require(
            isinstance(vec_raw, list) and len(vec_raw) == dim,
            f"{label}[{idx}]: vector length must be {dim}",
        )
        vec = [_parse_frac(x, f"{label}[{idx}].vec[{j}]") for j, x in enumerate(vec_raw)]
        for r in range(dim):
            for c in range(dim):
                mat[r][c] += w * vec[r] * vec[c]
    return mat


def _eval_cheb_2d_block(
    mat: list[list[Fraction]],
    mon: list[tuple[int, int]],
    wy_flag: bool,
    wt_flag: bool,
    poly: list[list[Fraction]],
) -> None:
    for r, (y1, t1) in enumerate(mon):
        for c, (y2, t2) in enumerate(mon):
            v = mat[r][c]
            if v == 0:
                continue
            yp = _cheb_mul_pairs_rat(y1, y2)
            tp = _cheb_mul_pairs_rat(t1, t2)
            if wy_flag:
                yp_w: dict[int, Fraction] = {}
                for ky, vy in yp:
                    for kw, vw in _cheb_mul_weight_rat(ky):
                        yp_w[kw] = yp_w.get(kw, Fraction(0)) + vy * vw
                yp = [(k, val) for k, val in yp_w.items() if val != 0]
            if wt_flag:
                tp_w: dict[int, Fraction] = {}
                for kt, vt in tp:
                    for kw, vw in _cheb_mul_weight_rat(kt):
                        tp_w[kw] = tp_w.get(kw, Fraction(0)) + vt * vw
                tp = [(k, val) for k, val in tp_w.items() if val != 0]
            for ky, vy in yp:
                for kt, vt in tp:
                    poly[ky][kt] += v * vy * vt


def _eval_cheb_1d_even_block(
    mat: list[list[Fraction]],
    w_flag: bool,
    poly: list[Fraction],
) -> None:
    dim = len(mat)
    for r in range(dim):
        for c in range(dim):
            v = mat[r][c]
            if v == 0:
                continue
            pairs = _cheb_mul_pairs_rat(r, c)
            if w_flag:
                pw: dict[int, Fraction] = {}
                for kk, vv in pairs:
                    for kw, vw in _cheb_mul_weight_rat(kk):
                        pw[kw] = pw.get(kw, Fraction(0)) + vv * vw
                pairs = [(k, val) for k, val in pw.items() if val != 0]
            for kk, vv in pairs:
                poly[kk] += v * vv


def _mons_2d(dy_k: int, dt_k: int) -> list[list[tuple[int, int]]]:
    return [
        [(i, j) for i in range(dy_k // 2 + 1) for j in range(dt_k // 2 + 1)],
        [(i, j) for i in range((dy_k - 2) // 2 + 1) for j in range(dt_k // 2 + 1)]
        if dy_k >= 2
        else [],
        [(i, j) for i in range(dy_k // 2 + 1) for j in range((dt_k - 2) // 2 + 1)]
        if dt_k >= 2
        else [],
        [(i, j) for i in range((dy_k - 2) // 2 + 1) for j in range((dt_k - 2) // 2 + 1)]
        if (dy_k >= 2 and dt_k >= 2)
        else [],
    ]


# ==============================================================================
# Pure-Stdlib Certificate Verifier
# ==============================================================================


def verify_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """Verify a rational Chebyshev Putinar-Lukacs Bareiss certificate using pure stdlib arithmetic.

    Raises CertificationError on any schema, positivity, Bareiss PD, or polynomial identity failure.
    Returns a summary dictionary on success.
    """
    t0 = time.perf_counter()
    _require(isinstance(cert, dict), "Certificate must be a JSON object")
    _require(
        cert.get("certificate_type") == "continuous_rosenbaum_chebyshev_sos_v1",
        f"Unsupported certificate_type: {cert.get('certificate_type')!r}",
    )
    sense = cert.get("sense")
    _require(sense in ("min", "max"), f"sense must be 'min' or 'max', got {sense!r}")
    sgn = Fraction(1) if sense == "max" else Fraction(-1)

    dy_m = cert.get("deg_y_moments")
    dy_sos = cert.get("deg_y_sos")
    deg_lam = cert.get("deg_lam")
    if not isinstance(dy_m, int) or isinstance(dy_m, bool) or dy_m < 1:
        raise CertificationError(f"Invalid deg_y_moments: {dy_m!r}")
    if (
        not isinstance(dy_sos, int)
        or isinstance(dy_sos, bool)
        or dy_sos < max(dy_m, 2)
        or dy_sos % 2 != 0
    ):
        raise CertificationError(
            f"deg_y_sos must be even and >= max(deg_y_moments, 2), got {dy_sos!r}"
        )
    if (
        not isinstance(deg_lam, int)
        or isinstance(deg_lam, bool)
        or deg_lam < 1
        or (deg_lam + 1) % 2 != 0
    ):
        raise CertificationError(
            f"deg_lam must be odd >= 1 (so dt = deg_lam + 1 is even), got {deg_lam!r}"
        )
    dy_m_i: int = dy_m
    dy_sos_i: int = dy_sos
    deg_lam_i: int = deg_lam
    dt = deg_lam_i + 1

    p0_r = _parse_frac(cert.get("p0_rat"), "p0_rat")
    p1_r = _parse_frac(cert.get("p1_rat"), "p1_rat")
    g_r = _parse_frac(cert.get("gamma_rat"), "gamma_rat")
    lo_b = _parse_frac(cert.get("bounds_low_rat"), "bounds_low_rat")
    hi_b = _parse_frac(cert.get("bounds_high_rat"), "bounds_high_rat")
    _require(p0_r > 0 and p1_r > 0 and p0_r + p1_r == 1, f"Invalid masses p0={p0_r}, p1={p1_r}")
    _require(g_r > 1, f"Certificate requires gamma_rat > 1, got {g_r}")
    _require(lo_b < hi_b, f"Invalid bounds ({lo_b}, {hi_b})")

    m0_raw = cert.get("m0_cheb_rat")
    m1_raw = cert.get("m1_cheb_rat")
    if not isinstance(m0_raw, list) or len(m0_raw) != dy_m + 1:
        raise CertificationError("m0_cheb_rat length mismatch")
    if not isinstance(m1_raw, list) or len(m1_raw) != dy_m + 1:
        raise CertificationError("m1_cheb_rat length mismatch")
    m0_r = [_parse_frac(s, f"m0_cheb_rat[{i}]") for i, s in enumerate(m0_raw)]
    m1_r = [_parse_frac(s, f"m1_cheb_rat[{i}]") for i, s in enumerate(m1_raw)]
    _require(
        m0_r[0] == p0_r and m1_r[0] == p1_r, "0th Chebyshev weighted moments must equal p0, p1"
    )

    unit_bound_r = _parse_frac(cert.get("certified_unit_bound_rat"), "certified_unit_bound_rat")
    ate_bound_r = _parse_frac(cert.get("certified_ate_bound_rat"), "certified_ate_bound_rat")
    _require(
        ate_bound_r == (hi_b - lo_b) * unit_bound_r,
        "certified_ate_bound_rat != (high - low) * certified_unit_bound_rat",
    )
    gamma_top_r = sgn * unit_bound_r

    a_raw = cert.get("a_rat")
    b_raw = cert.get("b_rat")
    c0_raw = cert.get("c0_rat")
    c1_raw = cert.get("c1_rat")
    if not (
        isinstance(a_raw, list)
        and len(a_raw) == dy_m + 1
        and all(isinstance(r, list) and len(r) == dt + 1 for r in a_raw)
    ):
        raise CertificationError("a_rat shape mismatch")
    if not (
        isinstance(b_raw, list)
        and len(b_raw) == dy_m + 1
        and all(isinstance(r, list) and len(r) == dt + 1 for r in b_raw)
    ):
        raise CertificationError("b_rat shape mismatch")
    if not isinstance(c0_raw, list) or len(c0_raw) != dt + 1:
        raise CertificationError("c0_rat length mismatch")
    if not isinstance(c1_raw, list) or len(c1_raw) != dt + 1:
        raise CertificationError("c1_rat length mismatch")
    a_r = [
        [_parse_frac(v, f"a_rat[{i}][{j}]") for j, v in enumerate(row)]
        for i, row in enumerate(a_raw)
    ]
    b_r = [
        [_parse_frac(v, f"b_rat[{i}][{j}]") for j, v in enumerate(row)]
        for i, row in enumerate(b_raw)
    ]
    c0_r = [_parse_frac(v, f"c0_rat[{j}]") for j, v in enumerate(c0_raw)]
    c1_r = [_parse_frac(v, f"c1_rat[{j}]") for j, v in enumerate(c1_raw)]

    mults = cert.get("multipliers")
    if not isinstance(mults, dict):
        raise CertificationError("Missing multipliers dict")
    mons_mult = _mons_2d(dy_sos, deg_lam)

    def eval_mult(name: str) -> list[list[Fraction]]:
        blks = mults.get(name)
        if not isinstance(blks, list) or len(blks) != 4:
            raise CertificationError(f"multipliers.{name} must have 4 blocks")
        poly = [[Fraction(0) for _ in range(deg_lam_i + 1)] for _ in range(dy_sos_i + 1)]
        flags = ((False, False), (True, False), (False, True), (True, True))
        for bi in range(4):
            mon = mons_mult[bi]
            if not mon:
                _require(blks[bi] == [], f"multipliers.{name}[{bi}] must be empty")
                continue
            mat = _reconstruct_psd_from_factors(blks[bi], len(mon), f"multipliers.{name}[{bi}]")
            _eval_cheb_2d_block(mat, mon, flags[bi][0], flags[bi][1], poly)
        return poly

    s1p_p = eval_mult("s1p")
    s1m_p = eval_mult("s1m")
    s0p_p = eval_mult("s0p")
    s0m_p = eval_mult("s0m")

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
            ai = a_r[iy][it] if iy <= dy_m_i else Fraction(0)
            bi = b_r[iy][it] if iy <= dy_m_i else Fraction(0)
            v1p = s1p_p[iy][it] if it <= deg_lam_i else Fraction(0)
            v1m = s1m_p[iy][it] if it <= deg_lam_i else Fraction(0)
            v0p = s0p_p[iy][it] if it <= deg_lam_i else Fraction(0)
            v0m = s0m_p[iy][it] if it <= deg_lam_i else Fraction(0)

            targs_2d[0][iy][it] = c0t + yt + ml_r(s1p_p, iy, it) - g_r * ml_r(s1m_p, iy, it)
            targs_2d[1][iy][it] = bi + yt - v1p + v1m
            targs_2d[2][iy][it] = c1t - yt - v0p + v0m
            targs_2d[3][iy][it] = ai - yt + ml_r(s0p_p, iy, it) - g_r * ml_r(s0m_p, iy, it)

    res_list = cert.get("residuals_2d")
    if not isinstance(res_list, list) or len(res_list) != 4:
        raise CertificationError("residuals_2d must have 4 entries")
    mons_res = _mons_2d(dy_sos, dt)
    n0 = len(mons_res[0])
    flags = ((False, False), (True, False), (False, True), (True, True))

    total_pivots = 0
    total_monoms = 0
    for idx_r in range(4):
        rc = res_list[idx_r]
        if not isinstance(rc, dict):
            raise CertificationError(f"residuals_2d[{idx_r}] must be a dict")
        g0_r = _unpack_upper_rat(rc.get("G0_upper"), n0, f"residuals_2d[{idx_r}].G0_upper")
        ok, ks = bareiss_check_exact_pd(g0_r)
        _require(ok and ks == n0, f"residuals_2d[{idx_r}] Bareiss PD failed at {ks}/{n0}")
        total_pivots += ks

        got = [[Fraction(0) for _ in range(dt + 1)] for _ in range(dy_sos + 1)]
        _eval_cheb_2d_block(g0_r, mons_res[0], False, False, got)
        for bi, key in ((1, "G1_factors"), (2, "G2_factors"), (3, "G3_factors")):
            mat = _reconstruct_psd_from_factors(
                rc.get(key), len(mons_res[bi]), f"residuals_2d[{idx_r}].{key}"
            )
            _eval_cheb_2d_block(mat, mons_res[bi], flags[bi][0], flags[bi][1], got)
        _require(
            got == targs_2d[idx_r], f"residuals_2d[{idx_r}] Chebyshev polynomial identity mismatch"
        )
        total_monoms += (dy_sos + 1) * (dt + 1)

    top = cert.get("top_1d")
    if not isinstance(top, dict):
        raise CertificationError("Missing top_1d block")
    ma = dt // 2 + 1
    mb = (dt - 2) // 2 + 1
    ga_r = _unpack_upper_rat(top.get("Ga_upper"), ma, "top_1d.Ga_upper")
    ok_t, ks_t = bareiss_check_exact_pd(ga_r)
    _require(ok_t and ks_t == ma, f"top_1d Bareiss PD failed at {ks_t}/{ma}")
    total_pivots += ks_t
    gb_r = _reconstruct_psd_from_factors(top.get("Gb_factors"), mb, "top_1d.Gb_factors")

    got_top = [Fraction(0) for _ in range(dt + 1)]
    _eval_cheb_1d_even_block(ga_r, False, got_top)
    _eval_cheb_1d_even_block(gb_r, True, got_top)

    for it in range(dt + 1):
        gt = gamma_top_r if it == 0 else Fraction(0)
        rh = (
            c0_r[it] * p0_r
            + c1_r[it] * p1_r
            + sum(
                (a_r[r][it] * m0_r[r] + b_r[r][it] * m1_r[r] for r in range(dy_m + 1)), Fraction(0)
            )
        )
        _require(got_top[it] == gt - rh, f"top_1d Chebyshev identity mismatch at degree {it}")
        total_monoms += 1

    return {
        "verified": True,
        "sense": sense,
        "gamma": float(g_r),
        "certified_ate_bound": float(ate_bound_r),
        "certified_ate_bound_rat": _frac_str(ate_bound_r),
        "bareiss_pivots": total_pivots,
        "expected_pivots": 4 * n0 + ma,
        "monomials_verified": total_monoms,
        "verify_sec": round(time.perf_counter() - t0, 4),
    }


def verify_certificate_file(path: str | Path) -> dict[str, Any]:
    """Load and verify a JSON certificate file (rejecting duplicate JSON keys)."""
    raw_text = Path(path).read_text(encoding="utf-8")

    def no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise CertificationError(f"Duplicate JSON key detected: {k!r}")
            out[k] = v
        return out

    cert = json.loads(raw_text, object_pairs_hook=no_dups)
    return verify_certificate(cert)


# ==============================================================================
# Certificate Generator (Native Clarabel strict-interior + Exact Rational Bareiss)
# ==============================================================================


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
    # Work top-down from highest (iy, it) to (0, 0)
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
            # Subtract full contribution of this update from rem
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

    Currently supports exact point-moment Unanchored Rosenbaum Gamma bounds (`sense="min"` or `"max"`).
    Requires odd `deg_lam >= 1` (default 3, so `dt = 4` is even and G0 covers all Chebyshev degrees).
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
    if deg_lam < 1 or (deg_lam + 1) % 2 != 0:
        raise ContractError(f"Certificate generation requires odd deg_lam >= 1, got {deg_lam}")

    t0 = time.perf_counter()
    tpl: PutinarLukacsTemplate = get_rosenbaum_template(summary.degree, deg_lam, False)
    sol = tpl.solve_raw(
        summary.p0,
        summary.p1,
        summary.m0_cheb,
        summary.m1_cheb,
        g_val,
        sense,
        strict_eps=strict_eps,
    )
    x = sol.x
    dy_m = tpl.dy_m
    dy_sos = tpl.dy_sos
    dt = tpl.dt
    sgn = Fraction(1) if sense == "max" else Fraction(-1)

    # Rationalize problem inputs consistently (preserving p0 + p1 = 1 and m_k[0] = p_k)
    p0_r = Fraction(summary.p0).limit_denominator(10**9)
    p1_r = Fraction(1) - p0_r
    g_r = Fraction(g_val).limit_denominator(10**9)
    lo_b = Fraction(summary.bounds[0]).limit_denominator(10**9)
    hi_b = Fraction(summary.bounds[1]).limit_denominator(10**9)
    m0_r = [p0_r] + [
        Fraction(float(summary.m0_cheb[r])).limit_denominator(10**9) for r in range(1, dy_m + 1)
    ]
    m1_r = [p1_r] + [
        Fraction(float(summary.m1_cheb[r])).limit_denominator(10**9) for r in range(1, dy_m + 1)
    ]

    def r_frac(v: float) -> Fraction:
        return Fraction(round(float(v) * denominator), denominator)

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
                facs_j, mat_use = _round_psd_factors(mat_np, denominator)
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
        if it <= deg_lam:
            acc += mid_l_r * s_poly[iy][it]
        for k in (it - 1, it + 1):
            if 0 <= k <= deg_lam:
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
            v1p = s1p_p[iy][it] if it <= deg_lam else Fraction(0)
            v1m = s1m_p[iy][it] if it <= deg_lam else Fraction(0)
            v0p = s0p_p[iy][it] if it <= deg_lam else Fraction(0)
            v0m = s0m_p[iy][it] if it <= deg_lam else Fraction(0)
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

    # Top univariate residual rt(t) (dt is even)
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
    gb_facs, gb_r = _round_psd_factors(gb_np, denominator)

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
                (a_r[r][it] * m0_r[r] + b_r[r][it] * m1_r[r] for r in range(dy_m + 1)), Fraction(0)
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
        "deg_lam": deg_lam,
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

    # Independent zero-float self-verification before returning!
    verify_certificate(cert)
    return cert
