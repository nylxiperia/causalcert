"""Exact O(n log n) piecewise-analytic empirical engine for Rosenbaum Gamma and MSM bounds.

Numerically stabilized via common outcome translation/scaling and dimensionless anchor
coordinates u1 in [0, 1], preventing overflow for extreme Gamma (up to ~1e308) and
catastrophic cancellation for large outcome shifts (e.g. 1e15 + [0, 1]).

Supports:
  - Unanchored Rosenbaum Gamma (exact global optimum over all lambda in [p1/(Gamma*p0), p1/p0]).
  - Tan's Marginal Sensitivity Model (MSM, fixed anchor lambda = p1/p0, ratio in [1/Gamma, Gamma]).
  - Exact discrete-stratum weighted aggregation (conditional on observed stratum weights).
  - Exact finite-sample DKW conservative bands (bounded support, conditional on arm counts).
  - Approximate percentile bootstrap confidence intervals.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .domain import (
    BoundResult,
    BoundSense,
    SampleData,
    SensitivityModel,
    UncertaintyMode,
    validate_finite_real,
    validate_gamma,
    validate_positive_int,
)
from .exceptions import ContractError, SolverFailedError


def _sorted_weighted_arrays(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    descending: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sort values and build cumulative probability `cw` and cumulative value `cv` (len n+1)."""
    order = np.argsort(values, kind="mergesort")
    if descending:
        order = order[::-1]
    z = values[order]
    w = weights[order]
    cw = np.empty(z.size + 1, dtype=np.float64)
    cw[0] = 0.0
    np.cumsum(w, out=cw[1:])
    cw[-1] = 1.0
    cv = np.empty(z.size + 1, dtype=np.float64)
    cv[0] = 0.0
    np.cumsum(w * z, out=cv[1:])
    return z, cw, cv


def _eval_tail_integral(
    u: NDArray[np.float64],
    z: NDArray[np.float64],
    cw: NDArray[np.float64],
    cv: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate piecewise-linear tail integral T(u) for sorted (z, cw, cv) and u in [0, 1]."""
    idx = np.searchsorted(cw, u, side="right") - 1
    idx = np.clip(idx, 0, z.size - 1)
    return cv[idx] + (u - cw[idx]) * z[idx]


def _shift_scale_pair(
    y0: NDArray[np.float64],
    y1: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Translate by common minimum and scale to [0, 1] to prevent catastrophic cancellation."""
    y_min = min(float(np.min(y0)), float(np.min(y1)))
    y_max = max(float(np.max(y0)), float(np.max(y1)))
    span = y_max - y_min
    if not math.isfinite(span):
        raise SolverFailedError("Outcome spread overflows float64")
    if span == 0.0:
        return np.zeros_like(y0), np.zeros_like(y1), 0.0
    return (y0 - y_min) / span, (y1 - y_min) / span, span


def _exact_weighted_rosenbaum_one_sense(
    y0: NDArray[np.float64],
    w0: NDArray[np.float64],
    y1: NDArray[np.float64],
    w1: NDArray[np.float64],
    p0: float,
    p1: float,
    gamma: float,
    sense: BoundSense,
) -> tuple[float, float]:
    """Exact global max or min of ATE under unanchored Rosenbaum Gamma in dimensionless coordinates."""
    y0_s, y1_s, span = _shift_scale_pair(y0, y1)
    if span == 0.0:
        return 0.0, p1 / p0

    y0_bar = float(np.dot(w0, y0_s))
    y1_bar = float(np.dot(w1, y1_s))
    if gamma == 1.0:
        return span * (y1_bar - y0_bar), p1 / p0

    # Dimensionless parameterization:
    #   g_inv = 1 / Gamma in (0, 1),   om = 1 - g_inv in (0, 1)
    #   u1 in [0, 1] is the high-weight fraction of Y1|X=1
    #   w(u1) = g_inv + om * u1 in [g_inv, 1]  (= lambda * p0 / p1)
    #   u0(u1) = g_inv * (1 - u1) / w(u1) in [0, 1]
    #   w0_eff(u0) = g_inv + om * u0 = g_inv / w(u1)
    # Every quantity stays bounded in [0, 1] even at Gamma = 1e308!
    g_inv = 1.0 / gamma
    om = 1.0 - g_inv

    if sense == "max":
        z1, cw1, cv1 = _sorted_weighted_arrays(y1_s, w1, descending=True)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0_s, w0, descending=False)
    else:
        z1, cw1, cv1 = _sorted_weighted_arrays(y1_s, w1, descending=False)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0_s, w0, descending=True)

    # Breakpoints in u1 in [0, 1]: u1 = cw1 and u0(u1) = cw0 <=> u1 = g_inv*(1 - cw0) / (g_inv + om*cw0)
    u1_from_0 = (g_inv * (1.0 - cw0)) / (g_inv + om * cw0)
    bps = np.unique(np.clip(np.concatenate(([0.0, 1.0], cw1, u1_from_0)), 0.0, 1.0))
    bps[0] = 0.0
    bps[-1] = 1.0

    def eval_ate_u1(u1_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        w_val = g_inv + om * u1_arr
        u0_arr = np.clip((g_inv * (1.0 - u1_arr)) / w_val, 0.0, 1.0)
        t1 = _eval_tail_integral(u1_arr, z1, cw1, cv1)
        t0 = _eval_tail_integral(u0_arr, z0, cw0, cv0)
        e_y1_x0 = p0 * (g_inv * y1_bar + om * t1) / w_val
        w0_val = g_inv + om * u0_arr
        e_y0_x1 = p1 * (g_inv * y0_bar + om * t0) / w0_val
        return (p1 * y1_bar + e_y1_x0) - (p0 * y0_bar + e_y0_x1)

    # Interior stationary point on each subinterval (bps[m], bps[m+1]) in w = g_inv + om * u1:
    #   e_y1_x0(w) = p0 * (B1 + C1 / w),  where C1 = g_inv*(y1_bar - B1) + om*A1
    #   e_y0_x1(w) = p1 * (B0 + (w / g_inv) * C0), where C0 = g_inv*(y0_bar - B0) + om*A0
    #   d(ATE)/dw = -p0*C1 / w^2 - (p1/g_inv)*C0 = 0
    #   => w* = sqrt( -(p0 * g_inv * C1) / (p1 * C0) ) = sqrt( (p0 * g_inv * (-C1)) / (p1 * C0) )
    mids = 0.5 * (bps[:-1] + bps[1:])
    w_mid = g_inv + om * mids
    u0_mid = np.clip((g_inv * (1.0 - mids)) / w_mid, 0.0, 1.0)

    k_seg = np.clip(np.searchsorted(cw1, mids, side="right") - 1, 0, z1.size - 1)
    j_seg = np.clip(np.searchsorted(cw0, u0_mid, side="right") - 1, 0, z0.size - 1)

    b1 = z1[k_seg]
    a1 = cv1[k_seg] - cw1[k_seg] * b1
    b0 = z0[j_seg]
    a0 = cv0[j_seg] - cw0[j_seg] * b0

    c1 = g_inv * (y1_bar - b1) + om * a1
    c0 = g_inv * (y0_bar - b0) + om * a0

    # Safe log-space sqrt to prevent overflow/underflow when g_inv ~ 1e-308
    num_s = -p0 * c1
    den_s = p1 * c0
    valid = (num_s != 0.0) & (den_s != 0.0) & ((num_s > 0.0) == (den_s > 0.0))
    log_w_star = np.where(
        valid,
        0.5
        * (
            math.log(g_inv)
            + np.log(np.where(valid, np.abs(num_s), 1.0))
            - np.log(np.where(valid, np.abs(den_s), 1.0))
        ),
        0.0,
    )
    w_star = np.where(
        valid & (log_w_star > -700.0) & (log_w_star < 1.0),
        np.exp(np.clip(log_w_star, -700.0, 1.0)),
        -1.0,
    )
    u1_star = (w_star - g_inv) / om
    in_seg = valid & (u1_star > bps[:-1]) & (u1_star < bps[1:])

    cand_u1 = np.concatenate((bps, u1_star[in_seg]))
    vals = eval_ate_u1(cand_u1)
    if not np.all(np.isfinite(vals)):
        raise SolverFailedError("Non-finite candidate encountered during empirical Rosenbaum solve")

    idx = int(np.argmax(vals)) if sense == "max" else int(np.argmin(vals))
    best_u1 = float(cand_u1[idx])
    best_lam = (g_inv + om * best_u1) * (p1 / p0)
    return float(span * vals[idx]), float(best_lam)


def _exact_weighted_msm_one_sense(
    y0: NDArray[np.float64],
    w0: NDArray[np.float64],
    y1: NDArray[np.float64],
    w1: NDArray[np.float64],
    p0: float,
    p1: float,
    gamma: float,
    sense: BoundSense,
) -> float:
    """Exact ATE bound under Tan's Marginal Sensitivity Model (overflow-free for all Gamma >= 1)."""
    y0_s, y1_s, span = _shift_scale_pair(y0, y1)
    if span == 0.0:
        return 0.0

    y0_bar = float(np.dot(w0, y0_s))
    y1_bar = float(np.dot(w1, y1_s))
    if gamma == 1.0:
        return float(span * (y1_bar - y0_bar))

    # Fixed anchor: u = 1 / (Gamma + 1), (Gamma - 1/Gamma) * T(u) = (1 - 1/Gamma) * (T(u) / u)
    # where T(u)/u = CVaR(u) stays strictly inside [0, 1] even for Gamma = 1e308!
    g_inv = 1.0 / gamma
    u_val = g_inv / (1.0 + g_inv)
    if sense == "max":
        z1, cw1, cv1 = _sorted_weighted_arrays(y1_s, w1, descending=True)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0_s, w0, descending=False)
    else:
        z1, cw1, cv1 = _sorted_weighted_arrays(y1_s, w1, descending=False)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0_s, w0, descending=True)

    if u_val <= 0.0:
        cvar1 = float(z1[0])
        cvar0 = float(z0[0])
    else:
        u_arr = np.array([u_val], dtype=np.float64)
        cvar1 = float(_eval_tail_integral(u_arr, z1, cw1, cv1)[0]) / u_val
        cvar0 = float(_eval_tail_integral(u_arr, z0, cw0, cv0)[0]) / u_val

    e_y1_x0 = p0 * (g_inv * y1_bar + (1.0 - g_inv) * cvar1)
    e_y0_x1 = p1 * (g_inv * y0_bar + (1.0 - g_inv) * cvar0)
    res = float(span * ((p1 * y1_bar + e_y1_x0) - (p0 * y0_bar + e_y0_x1)))
    if not math.isfinite(res):
        raise SolverFailedError("Non-finite result in empirical MSM solve")
    return res


def _dkw_shifted_distribution(
    y: NDArray[np.float64],
    eps: float,
    bounds: tuple[float, float],
    direction: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct exact FOSD-extreme weighted distribution inside the DKW band |F - F_hat| <= eps."""
    lo, hi = bounds
    eps_c = min(max(eps, 0.0), 1.0)
    if eps_c == 0.0:
        return y, np.full(y.size, 1.0 / y.size, dtype=np.float64)
    if eps_c >= 1.0:
        val = hi if direction == "high" else lo
        return np.array([val], dtype=np.float64), np.array([1.0], dtype=np.float64)

    n = y.size
    ys = np.sort(y)
    left = np.arange(n, dtype=np.float64) / n
    right = np.arange(1, n + 1, dtype=np.float64) / n
    if direction == "high":
        kept = np.maximum(0.0, right - np.maximum(left, eps_c))
        mask = kept > 0.0
        vals = np.concatenate((ys[mask], np.array([hi], dtype=np.float64)))
        wts = np.concatenate((kept[mask], np.array([eps_c], dtype=np.float64)))
    else:
        cutoff = 1.0 - eps_c
        kept = np.maximum(0.0, np.minimum(right, cutoff) - left)
        mask = kept > 0.0
        vals = np.concatenate((np.array([lo], dtype=np.float64), ys[mask]))
        wts = np.concatenate((np.array([eps_c], dtype=np.float64), kept[mask]))

    wts /= float(np.sum(wts))
    return vals, wts


def _solve_unstratified(
    y0: NDArray[np.float64],
    y1: NDArray[np.float64],
    gamma: float,
    model: SensitivityModel,
) -> tuple[float, float, dict[str, float]]:
    n0, n1 = y0.size, y1.size
    p0, p1 = n0 / (n0 + n1), n1 / (n0 + n1)
    w0 = np.full(n0, 1.0 / n0, dtype=np.float64)
    w1 = np.full(n1, 1.0 / n1, dtype=np.float64)
    if model == "rosenbaum":
        lo, lam_lo = _exact_weighted_rosenbaum_one_sense(y0, w0, y1, w1, p0, p1, gamma, "min")
        hi, lam_hi = _exact_weighted_rosenbaum_one_sense(y0, w0, y1, w1, p0, p1, gamma, "max")
        return lo, hi, {"lambda_at_min": lam_lo, "lambda_at_max": lam_hi}
    if model == "msm":
        lo = _exact_weighted_msm_one_sense(y0, w0, y1, w1, p0, p1, gamma, "min")
        hi = _exact_weighted_msm_one_sense(y0, w0, y1, w1, p0, p1, gamma, "max")
        return lo, hi, {"anchor_lambda": p1 / p0}
    raise ContractError(f"Unsupported model {model!r}; expected 'rosenbaum' or 'msm'")


def _solve_dkw_unstratified(
    y0: NDArray[np.float64],
    y1: NDArray[np.float64],
    bounds: tuple[float, float],
    gamma: float,
    model: SensitivityModel,
    log_two_over_alpha_arm: float,
) -> tuple[float, float]:
    n0, n1 = y0.size, y1.size
    p0, p1 = n0 / (n0 + n1), n1 / (n0 + n1)
    eps0 = math.sqrt(log_two_over_alpha_arm / (2.0 * n0))
    eps1 = math.sqrt(log_two_over_alpha_arm / (2.0 * n1))

    y0_lo, w0_lo = _dkw_shifted_distribution(y0, eps0, bounds, "low")
    y0_hi, w0_hi = _dkw_shifted_distribution(y0, eps0, bounds, "high")
    y1_lo, w1_lo = _dkw_shifted_distribution(y1, eps1, bounds, "low")
    y1_hi, w1_hi = _dkw_shifted_distribution(y1, eps1, bounds, "high")

    if model == "rosenbaum":
        ci_lo, _ = _exact_weighted_rosenbaum_one_sense(
            y0_hi, w0_hi, y1_lo, w1_lo, p0, p1, gamma, "min"
        )
        ci_hi, _ = _exact_weighted_rosenbaum_one_sense(
            y0_lo, w0_lo, y1_hi, w1_hi, p0, p1, gamma, "max"
        )
        return ci_lo, ci_hi
    if model == "msm":
        ci_lo = _exact_weighted_msm_one_sense(y0_hi, w0_hi, y1_lo, w1_lo, p0, p1, gamma, "min")
        ci_hi = _exact_weighted_msm_one_sense(y0_lo, w0_lo, y1_hi, w1_hi, p0, p1, gamma, "max")
        return ci_lo, ci_hi
    raise ContractError(f"Unsupported model {model!r}")


def solve_empirical_bounds(
    data: SampleData,
    gamma: float,
    *,
    model: SensitivityModel = "rosenbaum",
    uncertainty: UncertaintyMode = "none",
    alpha: float = 0.05,
    n_bootstrap: int = 400,
    seed: int = 0,
) -> BoundResult:
    """Compute exact empirical identification bounds (and optional CI) for SampleData."""
    g_val = validate_gamma(gamma)
    if model not in ("rosenbaum", "msm"):
        raise ContractError(f"Unsupported model {model!r}; expected 'rosenbaum' or 'msm'")
    if uncertainty not in ("none", "dkw", "bootstrap"):
        raise ContractError(
            f"uncertainty must be 'none', 'dkw', or 'bootstrap', got {uncertainty!r}"
        )
    alpha_v = validate_finite_real(alpha, "alpha")
    if uncertainty != "none" and not (0.0 < alpha_v < 1.0):
        raise ContractError(f"alpha must be in (0, 1), got {alpha!r}")
    if uncertainty == "dkw" and data.bounds is None:
        raise ContractError(
            "uncertainty='dkw' requires explicit bounded support bounds=(low, high) on SampleData; "
            "use uncertainty='bootstrap' for unbounded outcomes"
        )
    if uncertainty == "bootstrap":
        n_boot = validate_positive_int(n_bootstrap, "n_bootstrap", min_value=20)
        seed_i = validate_positive_int(seed, "seed", min_value=0)
    else:
        n_boot = 0
        seed_i = 0

    meta: dict[str, object] = {"n0": data.n0, "n1": data.n1, "stratified": data.strata0 is not None}

    if data.strata0 is None or data.strata1 is None:
        lo, hi, m_extra = _solve_unstratified(data.y0, data.y1, g_val, model)
        meta.update(m_extra)
        ci_lo: float | None = None
        ci_hi: float | None = None
        if uncertainty == "dkw":
            assert data.bounds is not None
            # log(2 / (alpha / 2)) = log(4) - log(alpha): immune to alpha -> 0 underflow
            log_term = math.log(4.0) - math.log(alpha_v)
            ci_lo, ci_hi = _solve_dkw_unstratified(
                data.y0, data.y1, data.bounds, g_val, model, log_term
            )
            meta["dkw_note"] = (
                "conservative finite-sample DKW band conditional on fixed arm counts (n0, n1), "
                "Bonferroni alpha/2 per arm"
            )
        elif uncertainty == "bootstrap":
            ci_lo, ci_hi = _bootstrap_ci_unstratified(data, g_val, model, alpha_v, n_boot, seed_i)
            meta["n_bootstrap"] = n_boot
            meta["bootstrap_note"] = (
                "approximate percentile bootstrap envelope (positive-arm-clipped resampling; "
                "asymptotic, no exact finite-sample coverage guarantee)"
            )
    else:
        groups = data._grouped_strata()
        n_strata = len(groups)
        lo = 0.0
        hi = 0.0
        ci_lo_acc = 0.0
        ci_hi_acc = 0.0
        log_term_s = math.log(4.0 * n_strata) - math.log(alpha_v) if uncertainty == "dkw" else 0.0
        for _k, y0_s, y1_s in groups:
            w_s = (y0_s.size + y1_s.size) / data.n
            lo_s, hi_s, _ = _solve_unstratified(y0_s, y1_s, g_val, model)
            lo += w_s * lo_s
            hi += w_s * hi_s
            if uncertainty == "dkw":
                assert data.bounds is not None
                c_lo_s, c_hi_s = _solve_dkw_unstratified(
                    y0_s, y1_s, data.bounds, g_val, model, log_term_s
                )
                ci_lo_acc += w_s * c_lo_s
                ci_hi_acc += w_s * c_hi_s
        meta["n_strata"] = n_strata
        if uncertainty == "dkw":
            ci_lo, ci_hi = ci_lo_acc, ci_hi_acc
            meta["dkw_note"] = (
                "conservative stratified union-bound DKW band conditional on fixed stratum-arm counts"
            )
        elif uncertainty == "bootstrap":
            ci_lo, ci_hi = _bootstrap_ci_stratified(
                groups, data.n, g_val, model, alpha_v, n_boot, seed_i
            )
            meta["n_bootstrap"] = n_boot
            meta["bootstrap_note"] = (
                "approximate percentile bootstrap envelope conditional on fixed stratum-arm counts"
            )
        else:
            ci_lo, ci_hi = None, None

    mb = data.manski_bounds
    return BoundResult(
        gamma=g_val,
        model=model,
        engine="exact_empirical_cvar",
        lower=lo,
        upper=hi,
        naive_ate=data.naive_ate,
        uncertainty=uncertainty,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        alpha=None if uncertainty == "none" else alpha_v,
        manski_lower=None if mb is None else mb[0],
        manski_upper=None if mb is None else mb[1],
        meta=meta,
    )


def _bootstrap_ci_unstratified(
    data: SampleData,
    gamma: float,
    model: SensitivityModel,
    alpha: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n0, n1 = data.n0, data.n1
    n = n0 + n1
    p1 = n1 / n
    los = np.empty(n_bootstrap, dtype=np.float64)
    his = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        k1 = int(rng.binomial(n, p1))
        k1 = min(max(k1, 1), n - 1)
        k0 = n - k1
        y0_b = data.y0[rng.integers(0, n0, size=k0)]
        y1_b = data.y1[rng.integers(0, n1, size=k1)]
        lo_b, hi_b, _ = _solve_unstratified(y0_b, y1_b, gamma, model)
        los[b] = lo_b
        his[b] = hi_b
    return float(np.quantile(los, alpha / 2.0)), float(np.quantile(his, 1.0 - alpha / 2.0))


def _bootstrap_ci_stratified(
    groups: list[tuple[object, NDArray[np.float64], NDArray[np.float64]]],
    n_total: int,
    gamma: float,
    model: SensitivityModel,
    alpha: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    los = np.empty(n_bootstrap, dtype=np.float64)
    his = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        lo_acc = 0.0
        hi_acc = 0.0
        for _k, y0_s, y1_s in groups:
            w_s = (y0_s.size + y1_s.size) / n_total
            y0_b = y0_s[rng.integers(0, y0_s.size, size=y0_s.size)]
            y1_b = y1_s[rng.integers(0, y1_s.size, size=y1_s.size)]
            lo_s, hi_s, _ = _solve_unstratified(y0_b, y1_b, gamma, model)
            lo_acc += w_s * lo_s
            hi_acc += w_s * hi_s
        los[b] = lo_acc
        his[b] = hi_acc
    return float(np.quantile(los, alpha / 2.0)), float(np.quantile(his, 1.0 - alpha / 2.0))
