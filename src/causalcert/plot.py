"""Optional Matplotlib visualization helpers for causalcert sensitivity curves.

Matplotlib is imported lazily so core `causalcert` retains zero plotting dependency.
Install via `pip install "causalcert[plot]"` to enable plotting.
"""

from __future__ import annotations

from typing import Any

from .domain import CriticalGammaResult, SensitivityCurve
from .exceptions import ContractError

# Petroff-aligned CVD-safe academic palette
_COLOR_ID = "#1f4e79"
_COLOR_CI = "#5790fc"
_COLOR_CRIT = "#e42536"
_COLOR_MUTED = "#57606a"


def plot_sensitivity_curve(
    curve: SensitivityCurve,
    *,
    critical_gamma: CriticalGammaResult | float | None = None,
    threshold: float | None = 0.0,
    show_manski: bool = False,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str = "Average Treatment Effect (ATE)",
    legend_loc: Any = "best",
    ax: Any | None = None,
) -> tuple[Any, Any]:
    """Plot a sensitivity bound curve with optional CI ribbon, threshold, and breakdown Gamma*.

    Parameters
    ----------
    curve:
        `SensitivityCurve` produced by `sensitivity_curve(...)`.
    critical_gamma:
        Optional `CriticalGammaResult` or numeric `float` to annotate breakdown confounding strength.
    threshold:
        Optional horizontal reference line (default `0.0`; pass `None` to hide).
    show_manski:
        If `True` and Manski bounds are available on the curve, draw dashed Manski envelope lines.
    ax:
        Optional existing Matplotlib `Axes`. Creates a clean `(fig, ax)` pair when omitted.
    """
    if not isinstance(curve, SensitivityCurve) or not curve.results:
        raise ContractError("curve must be a non-empty SensitivityCurve")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional extra guard
        raise ImportError(
            "matplotlib is required for plotting; install with `pip install 'causalcert[plot]'`"
        ) from exc

    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    else:
        fig = ax.figure

    # Order points by ascending Gamma for clean ribbon rendering
    pts = sorted(curve.results, key=lambda r: r.gamma)
    gammas = [r.gamma for r in pts]
    lowers = [r.lower for r in pts]
    uppers = [r.upper for r in pts]
    has_ci = all(r.ci_lower is not None and r.ci_upper is not None for r in pts)

    if has_ci:
        ci_lo = [float(r.ci_lower) for r in pts if r.ci_lower is not None]
        ci_hi = [float(r.ci_upper) for r in pts if r.ci_upper is not None]
        unc_mode = pts[0].uncertainty
        alpha_val = pts[0].alpha
        ci_pct = f" {int(round((1.0 - alpha_val) * 100))}%" if alpha_val is not None else ""
        band_label = (
            f"DKW{ci_pct} finite-sample band"
            if unc_mode == "dkw"
            else f"Bootstrap{ci_pct} approx. CI"
        )
        ax.fill_between(
            gammas,
            ci_lo,
            ci_hi,
            color=_COLOR_CI,
            alpha=0.18,
            label=band_label,
            zorder=1,
        )
        ax.plot(gammas, ci_lo, color=_COLOR_CI, lw=1.0, ls="--", alpha=0.8, zorder=2)
        ax.plot(gammas, ci_hi, color=_COLOR_CI, lw=1.0, ls="--", alpha=0.8, zorder=2)

    ax.fill_between(
        gammas,
        lowers,
        uppers,
        color=_COLOR_ID,
        alpha=0.22,
        label="Identification interval",
        zorder=3,
    )
    ax.plot(
        gammas,
        lowers,
        color=_COLOR_ID,
        lw=1.9,
        marker="o",
        ms=4.0,
        zorder=4,
    )
    ax.plot(
        gammas,
        uppers,
        color=_COLOR_ID,
        lw=1.9,
        marker="o",
        ms=4.0,
        zorder=4,
    )

    # Naive ATE marker at Gamma = 1.0 if in range
    naive_ate = pts[0].naive_ate
    if gammas[0] <= 1.0 + 1e-9:
        ax.scatter(
            [1.0],
            [naive_ate],
            color=_COLOR_ID,
            edgecolor="white",
            s=42,
            zorder=6,
            label=f"Naive ATE ({naive_ate:+.3g})",
        )

    if show_manski and pts[0].manski_lower is not None and pts[0].manski_upper is not None:
        ax.axhline(
            pts[0].manski_lower,
            color=_COLOR_MUTED,
            lw=1.0,
            ls=":",
            label="Manski bounds",
            zorder=1,
        )
        ax.axhline(pts[0].manski_upper, color=_COLOR_MUTED, lw=1.0, ls=":", zorder=1)

    if threshold is not None:
        ax.axhline(threshold, color="#1f2328", lw=1.0, ls="--", alpha=0.75, zorder=2)

    g_star: float | None = None
    if isinstance(critical_gamma, CriticalGammaResult):
        if critical_gamma.status == "found" and critical_gamma.gamma_critical is not None:
            g_star = critical_gamma.gamma_critical
    elif critical_gamma is not None:
        g_star = float(critical_gamma)

    if g_star is not None:
        ax.axvline(
            g_star,
            color=_COLOR_CRIT,
            lw=1.4,
            ls="-.",
            label=rf"Breakdown $\Gamma^* = {g_star:.3f}$",
            zorder=5,
        )

    model_label = (
        "Unanchored Rosenbaum" if curve.model == "rosenbaum" else "Marginal Sensitivity (MSM)"
    )
    ax.set_xlabel(xlabel or rf"Confounding strength $\Gamma$ ({model_label})")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=11, fontweight="semibold", pad=8)
    ax.grid(True, axis="y", linestyle="-", alpha=0.22, color="#8c959f")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc=legend_loc)
    if created_fig:
        fig.tight_layout()
    return fig, ax
