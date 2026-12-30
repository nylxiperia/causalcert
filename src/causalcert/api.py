"""High-level public API for causalcert sensitivity analysis and certification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from .certify import generate_certificate, verify_certificate, verify_certificate_file
from .domain import (
    BoundResult,
    BoundSense,
    CriticalGammaResult,
    MomentSummary,
    SampleData,
    SensitivityCurve,
    SensitivityModel,
    UncertaintyMode,
    validate_gamma,
)
from .empirical import solve_empirical_bounds
from .exceptions import ContractError
from .sos_clarabel import solve_sos_bounds

DataInput = SampleData | MomentSummary


def sensitivity_bounds(
    data: DataInput,
    gamma: float,
    *,
    model: SensitivityModel = "rosenbaum",
    uncertainty: UncertaintyMode = "none",
    alpha: float = 0.05,
    n_bootstrap: int = 400,
    seed: int = 0,
    deg_lam: int = 4,
) -> BoundResult:
    """Compute sensitivity bounds at a single confounding strength Gamma >= 1.

    Automatically dispatches to:
      - O(n log n) exact piecewise CVaR engine for `SampleData`
      - Native Clarabel Chebyshev Putinar-Lukacs SOS engine for `MomentSummary`
    """
    if isinstance(data, SampleData):
        return solve_empirical_bounds(
            data,
            gamma,
            model=model,
            uncertainty=uncertainty,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    if isinstance(data, MomentSummary):
        if uncertainty != "none":
            raise ContractError(
                "uncertainty='dkw'/'bootstrap' applies only to SampleData; "
                "for MomentSummary use Moment-DRO bands via MomentSummary.with_chebyshev_radius() "
                "or MomentSummary.from_chebyshev_bands()"
            )
        return solve_sos_bounds(data, gamma, model=model, deg_lam=deg_lam)
    raise ContractError(f"Expected SampleData or MomentSummary, got {type(data).__name__}")


def sensitivity_curve(
    data: DataInput,
    gammas: Sequence[float],
    *,
    model: SensitivityModel = "rosenbaum",
    uncertainty: UncertaintyMode = "none",
    alpha: float = 0.05,
    n_bootstrap: int = 400,
    seed: int = 0,
    deg_lam: int = 4,
) -> SensitivityCurve:
    """Evaluate sensitivity bounds across a sequence of Gamma values."""
    if not gammas:
        raise ContractError("gammas must be a non-empty sequence")
    clean_gammas = [validate_gamma(g) for g in gammas]
    results = tuple(
        sensitivity_bounds(
            data,
            g,
            model=model,
            uncertainty=uncertainty,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            seed=seed,
            deg_lam=deg_lam,
        )
        for g in clean_gammas
    )
    return SensitivityCurve(model=model, engine=results[0].engine, results=results)


def find_critical_gamma(
    data: DataInput,
    *,
    threshold: float = 0.0,
    direction: Literal["positive", "negative"] = "positive",
    model: SensitivityModel = "rosenbaum",
    uncertainty: UncertaintyMode = "none",
    alpha: float = 0.05,
    n_bootstrap: int = 400,
    seed: int = 0,
    deg_lam: int = 4,
    max_gamma: float = 100.0,
    tol: float = 1e-4,
) -> CriticalGammaResult:
    """Find the breakdown confounding strength Gamma* where the bound crosses `threshold`.

    - direction='positive': finds smallest Gamma >= 1 where lower bound <= threshold.
    - direction='negative': finds smallest Gamma >= 1 where upper bound >= threshold.
    When `uncertainty != 'none'` on SampleData, evaluates the conservative CI endpoint (`ci_lower` / `ci_upper`).
    """
    if direction not in ("positive", "negative"):
        raise ContractError(f"direction must be 'positive' or 'negative', got {direction!r}")
    max_g = validate_gamma(max_gamma)
    if max_g <= 1.0:
        raise ContractError(f"max_gamma must be > 1.0, got {max_gamma}")
    if tol <= 0.0:
        raise ContractError(f"tol must be > 0, got {tol}")

    def eval_pt(g: float) -> BoundResult:
        return sensitivity_bounds(
            data,
            g,
            model=model,
            uncertainty=uncertainty,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            seed=seed,
            deg_lam=deg_lam,
        )

    def holds(res: BoundResult) -> bool:
        if direction == "positive":
            val = (
                res.ci_lower if (uncertainty != "none" and res.ci_lower is not None) else res.lower
            )
            return val > threshold
        val = res.ci_upper if (uncertainty != "none" and res.ci_upper is not None) else res.upper
        return val < threshold

    r1 = eval_pt(1.0)
    if not holds(r1):
        return CriticalGammaResult(
            threshold=threshold,
            direction=direction,
            model=model,
            engine=r1.engine,
            gamma_critical=1.0,
            status="already_crossed_at_1",
            bound_at_critical=r1,
            max_gamma_searched=max_g,
        )

    # Exponential bracket up to max_g
    lo_g = 1.0
    hi_g = min(2.0, max_g)
    r_hi = eval_pt(hi_g)
    while holds(r_hi) and hi_g < max_g:
        lo_g = hi_g
        hi_g = min(hi_g * 2.0, max_g)
        r_hi = eval_pt(hi_g)

    if holds(r_hi):
        return CriticalGammaResult(
            threshold=threshold,
            direction=direction,
            model=model,
            engine=r_hi.engine,
            gamma_critical=None,
            status="exceeds_max_gamma",
            bound_at_critical=r_hi,
            max_gamma_searched=max_g,
        )

    # Monotone bisection on [lo_g, hi_g]
    while (hi_g - lo_g) > tol:
        mid = 0.5 * (lo_g + hi_g)
        r_mid = eval_pt(mid)
        if holds(r_mid):
            lo_g = mid
        else:
            hi_g = mid
            r_hi = r_mid

    return CriticalGammaResult(
        threshold=threshold,
        direction=direction,
        model=model,
        engine=r_hi.engine,
        gamma_critical=hi_g,
        status="found",
        bound_at_critical=r_hi,
        max_gamma_searched=max_g,
    )


def certify_bound(
    summary: MomentSummary,
    gamma: float,
    *,
    sense: BoundSense = "min",
    deg_lam: int = 3,
    strict_eps: float = 5e-4,
    margin: float = 2e-4,
    denominator: int = 10_000_000,
) -> dict[str, Any]:
    """Generate and self-verify a zero-float rational Bareiss certificate for a MomentSummary bound."""
    if not isinstance(summary, MomentSummary):
        raise ContractError(f"certify_bound requires a MomentSummary, got {type(summary).__name__}")
    return generate_certificate(
        summary,
        gamma,
        sense=sense,
        deg_lam=deg_lam,
        strict_eps=strict_eps,
        margin=margin,
        denominator=denominator,
    )


__all__ = [
    "sensitivity_bounds",
    "sensitivity_curve",
    "find_critical_gamma",
    "certify_bound",
    "verify_certificate",
    "verify_certificate_file",
]
