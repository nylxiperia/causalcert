"""Exact O(n log n) piecewise-analytic empirical engine for Rosenbaum Gamma and MSM bounds.

Supports:
  - Unanchored Rosenbaum Gamma (exact global optimum over lambda in [p1/(Gamma*p0), p1/p0],
    zero grid approximation, exact comonotonic coupling, works for unbounded outcomes).
  - Tan's Marginal Sensitivity Model (MSM, fixed anchor lambda = p1/p0, ratio in [1/Gamma, Gamma]).
  - Exact discrete-stratum weighted aggregation.
  - Exact finite-sample DKW conservative bands (bounded support, conditional on arm counts).
  - Joint nonparametric bootstrap confidence intervals for identification endpoints.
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
    validate_gamma,
)
from .exceptions import ContractError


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
    cw[-1] = 1.0  # eliminate trailing 1e-16 drift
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
    """Exact global max or min of ATE under unanchored Rosenbaum Gamma for weighted empirical laws."""
    y0_bar = float(np.dot(w0, y0))
    y1_bar = float(np.dot(w1, y1))
    if gamma == 1.0:
        return y1_bar - y0_bar, p1 / p0

    lam_lo = p1 / (gamma * p0)
    lam_hi = p1 / p0

    if sense == "max":
        z1, cw1, cv1 = _sorted_weighted_arrays(y1, w1, descending=True)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0, w0, descending=False)
    else:
        z1, cw1, cv1 = _sorted_weighted_arrays(y1, w1, descending=False)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0, w0, descending=True)

    # All lambda breakpoints where u1(lam) hits cw1 or u0(lam) hits cw0
    lam_bp1 = (p1 / (gamma * p0)) * (1.0 + (gamma - 1.0) * cw1)
    lam_bp0 = p1 / (p0 * (1.0 + (gamma - 1.0) * cw0))

    bps = np.unique(np.concatenate(([lam_lo, lam_hi], lam_bp1, lam_bp0)))
    bps = bps[(bps >= lam_lo - 1e-15) & (bps <= lam_hi + 1e-15)]
    bps[0] = lam_lo
    bps[-1] = lam_hi

    def eval_ate(lams: NDArray[np.float64]) -> NDArray[np.float64]:
        u1 = np.clip((gamma * lams * p0 / p1 - 1.0) / (gamma - 1.0), 0.0, 1.0)
        u0 = np.clip((p1 / (lams * p0) - 1.0) / (gamma - 1.0), 0.0, 1.0)
        t1 = _eval_tail_integral(u1, z1, cw1, cv1)
        t0 = _eval_tail_integral(u0, z0, cw0, cv0)
        e_y1_x0 = (p1 / (gamma * lams)) * (y1_bar + (gamma - 1.0) * t1)
        e_y0_x1 = (lams * p0) * (y0_bar + (gamma - 1.0) * t0)
        return (p1 * y1_bar + e_y1_x0) - (p0 * y0_bar + e_y0_x1)

    # On each subinterval (bps[m], bps[m+1]), ATE(lam) = const + K_inv / lam + K_lin * lam.
    mids = 0.5 * (bps[:-1] + bps[1:])
    u1_mid = np.clip((gamma * mids * p0 / p1 - 1.0) / (gamma - 1.0), 0.0, 1.0)
    u0_mid = np.clip((p1 / (mids * p0) - 1.0) / (gamma - 1.0), 0.0, 1.0)

    k_seg = np.clip(np.searchsorted(cw1, u1_mid, side="right") - 1, 0, z1.size - 1)
    j_seg = np.clip(np.searchsorted(cw0, u0_mid, side="right") - 1, 0, z0.size - 1)

    b1 = z1[k_seg]
    a1 = cv1[k_seg] - cw1[k_seg] * b1
    b0 = z0[j_seg]
    a0 = cv0[j_seg] - cw0[j_seg] * b0

    k_inv = (p1 / gamma) * (y1_bar + (gamma - 1.0) * a1 - b1)
    k_lin = -p0 * (y0_bar + (gamma - 1.0) * a0 - b0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = k_inv / k_lin
    valid = (k_lin != 0.0) & (ratio > 0.0)
    lam_star = np.sqrt(np.where(valid, ratio, 1.0))
    in_seg = valid & (lam_star > bps[:-1]) & (lam_star < bps[1:])

    cand_lams = np.concatenate((bps, lam_star[in_seg]))
    vals = eval_ate(cand_lams)

    idx = int(np.argmax(vals)) if sense == "max" else int(np.argmin(vals))
    return float(vals[idx]), float(cand_lams[idx])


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
    """Exact ATE bound under Tan's Marginal Sensitivity Model (fixed anchor lambda = p1/p0)."""
    y0_bar = float(np.dot(w0, y0))
    y1_bar = float(np.dot(w1, y1))
    if gamma == 1.0:
        return y1_bar - y0_bar

    # Fixed anchor: (1/Gamma)*(p1/p0) * mu0 <= mu1 <= Gamma*(p1/p0) * mu0.
    # For both arms, high-weight fraction is u = (1 - 1/Gamma) / (Gamma - 1/Gamma) = 1 / (Gamma + 1).
    u = np.array([1.0 / (gamma + 1.0)], dtype=np.float64)
    if sense == "max":
        z1, cw1, cv1 = _sorted_weighted_arrays(y1, w1, descending=True)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0, w0, descending=False)
    else:
        z1, cw1, cv1 = _sorted_weighted_arrays(y1, w1, descending=False)
        z0, cw0, cv0 = _sorted_weighted_arrays(y0, w0, descending=True)

    t1 = float(_eval_tail_integral(u, z1, cw1, cv1)[0])
    t0 = float(_eval_tail_integral(u, z0, cw0, cv0)[0])

    # E[Y1 | X=0] = (1/Gamma)*y1_bar + (Gamma - 1/Gamma)*T1(u)
    e_y1_x0 = p0 * ((1.0 / gamma) * y1_bar + (gamma - 1.0 / gamma) * t1)
    # E[Y0 | X=1] = (1/Gamma)*y0_bar + (Gamma - 1/Gamma)*T0(u)
    e_y0_x1 = p1 * ((1.0 / gamma) * y0_bar + (gamma - 1.0 / gamma) * t0)
    return float((p1 * y1_bar + e_y1_x0) - (p0 * y0_bar + e_y0_x1))


def _dkw_shifted_distribution(
    y: NDArray[np.float64],
    eps: float,
    bounds: tuple[float, float],
    direction: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct exact FOSD-extreme weighted distribution inside the DKW band |F - F_hat| <= eps.

    direction == 'high': shifts `eps` mass from bottom of F_hat to `bounds[1]` (stochastically largest).
    direction == 'low':  shifts `eps` mass from top of F_hat to `bounds[0]` (stochastically smallest).
    """
    lo, hi = bounds
    eps_c = min(max(eps, 0.0), 1.0)
    if eps_c == 0.0:
        return y, np.full(y.size, 1.0 / y.size, dtype=np.float64)
    if eps_c >= 1.0:
        val = hi if direction == "high" else lo
        return np.array([val], dtype=np.float64), np.array([1.0], dtype=np.float64)

    n = y.size
    ys = np.sort(y)
    # Unweighted quantile intervals are [i/n, (i+1)/n].
    if direction == "high":
        # Keep probability mass overlapping [eps_c, 1.0], move [0, eps_c] to hi.
        left = np.arange(n, dtype=np.float64) / n
        right = np.arange(1, n + 1, dtype=np.float64) / n
        kept = np.maximum(0.0, right - np.maximum(left, eps_c))
        mask = kept > 0.0
        vals = np.concatenate((ys[mask], np.array([hi], dtype=np.float64)))
        wts = np.concatenate((kept[mask], np.array([eps_c], dtype=np.float64)))
    else:
        # Keep probability mass overlapping [0, 1.0 - eps_c], move [1.0 - eps_c, 1.0] to lo.
        cutoff = 1.0 - eps_c
        left = np.arange(n, dtype=np.float64) / n
        right = np.arange(1, n + 1, dtype=np.float64) / n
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
    alpha_arm: float,
) -> tuple[float, float]:
    n0, n1 = y0.size, y1.size
    p0, p1 = n0 / (n0 + n1), n1 / (n0 + n1)
    eps0 = math.sqrt(math.log(2.0 / alpha_arm) / (2.0 * n0))
    eps1 = math.sqrt(math.log(2.0 / alpha_arm) / (2.0 * n1))

    y0_lo, w0_lo = _dkw_shifted_distribution(y0, eps0, bounds, "low")
    y0_hi, w0_hi = _dkw_shifted_distribution(y0, eps0, bounds, "high")
    y1_lo, w1_lo = _dkw_shifted_distribution(y1, eps1, bounds, "low")
    y1_hi, w1_hi = _dkw_shifted_distribution(y1, eps1, bounds, "high")

    if model == "rosenbaum":
        # Monotonicity in FOSD: min ATE uses (y1_lo, y0_hi); max ATE uses (y1_hi, y0_lo).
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
    """Compute exact empirical identification bounds (and optional finite-sample CI) for SampleData."""
    g_val = validate_gamma(gamma)
    if uncertainty not in ("none", "dkw", "bootstrap"):
        raise ContractError(
            f"uncertainty must be 'none', 'dkw', or 'bootstrap', got {uncertainty!r}"
        )
    if uncertainty != "none" and not (0.0 < alpha < 1.0):
        raise ContractError(f"alpha must be in (0, 1), got {alpha!r}")
    if uncertainty == "dkw" and data.bounds is None:
        raise ContractError(
            "uncertainty='dkw' requires explicit bounded support bounds=(low, high) on SampleData; "
            "use uncertainty='bootstrap' for unbounded outcomes"
        )
    if uncertainty == "bootstrap" and n_bootstrap < 20:
        raise ContractError(f"n_bootstrap must be >= 20, got {n_bootstrap}")

    meta: dict[str, object] = {"n0": data.n0, "n1": data.n1, "stratified": data.strata0 is not None}

    if data.strata0 is None or data.strata1 is None:
        lo, hi, m_extra = _solve_unstratified(data.y0, data.y1, g_val, model)
        meta.update(m_extra)
        ci_lo: float | None = None
        ci_hi: float | None = None
        if uncertainty == "dkw":
            assert data.bounds is not None
            # Bonferroni across the two arms (conditional on observed arm counts n0, n1)
            ci_lo, ci_hi = _solve_dkw_unstratified(
                data.y0, data.y1, data.bounds, g_val, model, alpha / 2.0
            )
            meta["dkw_note"] = (
                "exact finite-sample coverage conditional on (n0, n1), Bonferroni alpha/2 per arm"
            )
        elif uncertainty == "bootstrap":
            ci_lo, ci_hi = _bootstrap_ci_unstratified(data, g_val, model, alpha, n_bootstrap, seed)
            meta["n_bootstrap"] = n_bootstrap
    else:
        strata_vals = np.unique(data.strata0)
        n_strata = int(strata_vals.size)
        lo = 0.0
        hi = 0.0
        ci_lo_acc = 0.0
        ci_hi_acc = 0.0
        for s_val in strata_vals:
            y0_s = data.y0[data.strata0 == s_val]
            y1_s = data.y1[data.strata1 == s_val]
            w_s = (y0_s.size + y1_s.size) / data.n
            lo_s, hi_s, _ = _solve_unstratified(y0_s, y1_s, g_val, model)
            lo += w_s * lo_s
            hi += w_s * hi_s
            if uncertainty == "dkw":
                assert data.bounds is not None
                # Union bound across 2 * n_strata arm distributions
                c_lo_s, c_hi_s = _solve_dkw_unstratified(
                    y0_s, y1_s, data.bounds, g_val, model, alpha / (2.0 * n_strata)
                )
                ci_lo_acc += w_s * c_lo_s
                ci_hi_acc += w_s * c_hi_s
        meta["n_strata"] = n_strata
        if uncertainty == "dkw":
            ci_lo, ci_hi = ci_lo_acc, ci_hi_acc
            meta["dkw_note"] = (
                "stratified union-bound finite-sample coverage conditional on stratum-arm counts"
            )
        elif uncertainty == "bootstrap":
            ci_lo, ci_hi = _bootstrap_ci_stratified(data, g_val, model, alpha, n_bootstrap, seed)
            meta["n_bootstrap"] = n_bootstrap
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
        alpha=None if uncertainty == "none" else alpha,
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
        # Jointly resample arm count (clipped to keep positivity) and within-arm outcomes
        k1 = int(rng.binomial(n, p1))
        k1 = min(max(k1, 1), n - 1)
        k0 = n - k1
        y0_b = data.y0[rng.integers(0, n0, size=k0)]
        y1_b = data.y1[rng.integers(0, n1, size=k1)]
        lo_b, hi_b, _ = _solve_unstratified(y0_b, y1_b, gamma, model)
        los[b] = lo_b
        his[b] = hi_b
    # Imbens-Manski / conservative two-sided (alpha/2) percentile outer envelope
    return float(np.quantile(los, alpha / 2.0)), float(np.quantile(his, 1.0 - alpha / 2.0))


def _bootstrap_ci_stratified(
    data: SampleData,
    gamma: float,
    model: SensitivityModel,
    alpha: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    assert data.strata0 is not None and data.strata1 is not None
    rng = np.random.default_rng(seed)
    strata_vals = np.unique(data.strata0)
    groups = [(data.y0[data.strata0 == s], data.y1[data.strata1 == s]) for s in strata_vals]
    los = np.empty(n_bootstrap, dtype=np.float64)
    his = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        lo_acc = 0.0
        hi_acc = 0.0
        for y0_s, y1_s in groups:
            w_s = (y0_s.size + y1_s.size) / data.n
            y0_b = y0_s[rng.integers(0, y0_s.size, size=y0_s.size)]
            y1_b = y1_s[rng.integers(0, y1_s.size, size=y1_s.size)]
            lo_s, hi_s, _ = _solve_unstratified(y0_b, y1_b, gamma, model)
            lo_acc += w_s * lo_s
            hi_acc += w_s * hi_s
        los[b] = lo_acc
        his[b] = hi_acc
    return float(np.quantile(los, alpha / 2.0)), float(np.quantile(his, 1.0 - alpha / 2.0))
