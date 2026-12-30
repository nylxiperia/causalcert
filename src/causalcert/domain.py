"""Core domain value objects, affine coordinate maps, Chebyshev basis, and moment validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .exceptions import ContractError, InfeasibleMomentsError

SensitivityModel = Literal["rosenbaum", "msm"]
UncertaintyMode = Literal["none", "dkw", "bootstrap"]
BoundSense = Literal["min", "max"]


def validate_gamma(gamma: float) -> float:
    """Validate sensitivity parameter Gamma >= 1 (finite real)."""
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.floating, np.integer)):
        raise ContractError(f"gamma must be a real number, got {type(gamma).__name__}")
    val = float(gamma)
    if not math.isfinite(val) or val < 1.0:
        raise ContractError(f"gamma must be finite and >= 1.0, got {gamma!r}")
    return val


def validate_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    """Validate bounded outcome interval (low, high) with low < high."""
    if len(bounds) != 2:
        raise ContractError(f"bounds must be a (low, high) 2-tuple, got length {len(bounds)}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ContractError(f"bounds must be finite numbers, got {bounds!r}")
    if lo >= hi:
        raise ContractError(f"bounds must satisfy low < high, got ({lo}, {hi})")
    return lo, hi


def shifted_chebyshev_matrix(max_deg: int) -> NDArray[np.float64]:
    """Lower-triangular matrix C where T_k(2y - 1) = sum_{r=0}^k C[k, r] * y^r."""
    if max_deg < 0:
        raise ContractError(f"max_deg must be >= 0, got {max_deg}")
    mat = np.zeros((max_deg + 1, max_deg + 1), dtype=np.float64)
    mat[0, 0] = 1.0
    if max_deg >= 1:
        mat[1, 0] = -1.0
        mat[1, 1] = 2.0
    for k in range(2, max_deg + 1):
        # T_k(2y - 1) = 2(2y - 1) T_{k-1}(2y - 1) - T_{k-2}(2y - 1)
        mat[k, :k] -= 2.0 * mat[k - 1, :k]
        mat[k, 1 : k + 1] += 4.0 * mat[k - 1, :k]
        mat[k, : k - 1] -= mat[k - 2, : k - 1]
    return mat


def shifted_chebyshev_coeffs_exact(max_deg: int) -> list[list[Fraction]]:
    """Exact rational coefficients of T_k(2y - 1) in monomial powers y^r."""
    if max_deg < 0:
        raise ContractError(f"max_deg must be >= 0, got {max_deg}")
    polys: list[list[Fraction]] = [[Fraction(1)]]
    if max_deg >= 1:
        polys.append([Fraction(-1), Fraction(2)])
    for _ in range(2, max_deg + 1):
        p1, p2 = polys[-1], polys[-2]
        nxt = [Fraction(0)] * (len(p1) + 1)
        for k, v in enumerate(p1):
            nxt[k] -= 2 * v
            nxt[k + 1] += 4 * v
        for k, v in enumerate(p2):
            nxt[k] -= v
        polys.append(nxt)
    return polys


def affine_moments_to_unit(
    raw_moments: NDArray[np.float64],
    bounds: tuple[float, float],
) -> NDArray[np.float64]:
    """Transform conditional raw moments E[Y^r] on [low, high] to E[((Y - low)/(high - low))^r] on [0, 1]."""
    lo, hi = bounds
    span = hi - lo
    deg = len(raw_moments) - 1
    out = np.zeros(deg + 1, dtype=np.float64)
    out[0] = 1.0
    for k in range(1, deg + 1):
        acc = 0.0
        for r in range(k + 1):
            acc += math.comb(k, r) * ((-lo) ** (k - r)) * float(raw_moments[r])
        out[k] = acc / (span**k)
    return out


def validate_hausdorff_moments(
    unit_moments: NDArray[np.float64],
    *,
    label: str = "moments",
    tol: float = 1e-8,
) -> None:
    """Verify necessary and sufficient Hausdorff Hankel PSD conditions on [0, 1]."""
    d = len(unit_moments) - 1
    if d < 1:
        raise ContractError(
            f"{label}: need at least degree 1 (mean), got length {len(unit_moments)}"
        )
    if not np.all(np.isfinite(unit_moments)):
        raise ContractError(f"{label}: contains non-finite values")
    if abs(float(unit_moments[0]) - 1.0) > 1e-9:
        raise ContractError(f"{label}: conditional 0th moment must be 1.0, got {unit_moments[0]}")

    m = unit_moments
    if d % 2 == 0:
        k = d // 2
        h0 = np.array([[m[i + j] for j in range(k + 1)] for i in range(k + 1)], dtype=np.float64)
        min_eig0 = float(np.min(np.linalg.eigvalsh(h0)))
        if min_eig0 < -tol:
            raise InfeasibleMomentsError(
                f"{label}: violates Hausdorff Hankel PSD condition H_0 >= 0 (min eig = {min_eig0:.3e})"
            )
        h1 = np.array(
            [[m[i + j + 1] - m[i + j + 2] for j in range(k)] for i in range(k)],
            dtype=np.float64,
        )
        min_eig1 = float(np.min(np.linalg.eigvalsh(h1)))
        if min_eig1 < -tol:
            raise InfeasibleMomentsError(
                f"{label}: violates [0, 1] support Hankel condition H_1 >= 0 (min eig = {min_eig1:.3e})"
            )
    else:
        k = (d - 1) // 2
        hp = np.array(
            [[m[i + j + 1] for j in range(k + 1)] for i in range(k + 1)],
            dtype=np.float64,
        )
        hm = np.array(
            [[m[i + j] - m[i + j + 1] for j in range(k + 1)] for i in range(k + 1)],
            dtype=np.float64,
        )
        min_eig_p = float(np.min(np.linalg.eigvalsh(hp)))
        min_eig_m = float(np.min(np.linalg.eigvalsh(hm)))
        if min_eig_p < -tol or min_eig_m < -tol:
            raise InfeasibleMomentsError(
                f"{label}: violates odd-degree Hausdorff conditions on [0, 1] "
                f"(min eigs = {min_eig_p:.3e}, {min_eig_m:.3e})"
            )


def _as_clean_1d_float(arr: ArrayLike, name: str) -> NDArray[np.float64]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1:
        raise ContractError(f"{name} must be a 1D array, got shape {a.shape}")
    if a.size == 0:
        raise ContractError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ContractError(f"{name} contains NaN or Inf values")
    return np.array(a, dtype=np.float64, copy=True)


@dataclass(frozen=True)
class SampleData:
    """Validated microdata for binary treatment X in {0, 1} and continuous outcome Y.

    Optional `strata` enables exact discrete-stratum weighted aggregation without ML black boxes.
    Optional `bounds=(low, high)` enforces support membership and enables Manski / DKW / SOS views.
    """

    y0: NDArray[np.float64]
    y1: NDArray[np.float64]
    bounds: tuple[float, float] | None = None
    strata0: NDArray[Any] | None = None
    strata1: NDArray[Any] | None = None

    def __post_init__(self) -> None:
        y0 = _as_clean_1d_float(self.y0, "y0")
        y1 = _as_clean_1d_float(self.y1, "y1")
        object.__setattr__(self, "y0", y0)
        object.__setattr__(self, "y1", y1)

        if self.bounds is not None:
            lo, hi = validate_bounds(self.bounds)
            object.__setattr__(self, "bounds", (lo, hi))
            if float(np.min(y0)) < lo - 1e-12 or float(np.max(y0)) > hi + 1e-12:
                raise ContractError(
                    f"y0 has values outside declared bounds ({lo}, {hi}): "
                    f"[{float(np.min(y0))}, {float(np.max(y0))}]"
                )
            if float(np.min(y1)) < lo - 1e-12 or float(np.max(y1)) > hi + 1e-12:
                raise ContractError(
                    f"y1 has values outside declared bounds ({lo}, {hi}): "
                    f"[{float(np.min(y1))}, {float(np.max(y1))}]"
                )

        if (self.strata0 is None) != (self.strata1 is None):
            raise ContractError("strata0 and strata1 must either both be provided or both be None")
        if self.strata0 is not None and self.strata1 is not None:
            s0 = np.asarray(self.strata0)
            s1 = np.asarray(self.strata1)
            if s0.ndim != 1 or s0.shape[0] != y0.shape[0]:
                raise ContractError(
                    f"strata0 shape {s0.shape} does not match y0 length {y0.shape[0]}"
                )
            if s1.ndim != 1 or s1.shape[0] != y1.shape[0]:
                raise ContractError(
                    f"strata1 shape {s1.shape} does not match y1 length {y1.shape[0]}"
                )
            u0 = set(s0.tolist())
            u1 = set(s1.tolist())
            if u0 != u1:
                missing_in_1 = sorted(u0 - u1, key=str)
                missing_in_0 = sorted(u1 - u0, key=str)
                raise ContractError(
                    f"Positivity violation across strata: control-only={missing_in_1}, treated-only={missing_in_0}"
                )
            object.__setattr__(self, "strata0", s0)
            object.__setattr__(self, "strata1", s1)

    @property
    def n0(self) -> int:
        return int(self.y0.size)

    @property
    def n1(self) -> int:
        return int(self.y1.size)

    @property
    def n(self) -> int:
        return self.n0 + self.n1

    @property
    def p0(self) -> float:
        return self.n0 / self.n

    @property
    def p1(self) -> float:
        return self.n1 / self.n

    @property
    def naive_ate(self) -> float:
        if self.strata0 is None or self.strata1 is None:
            return float(np.mean(self.y1) - np.mean(self.y0))
        total = 0.0
        for s_val in np.unique(self.strata0):
            m0 = self.y0[self.strata0 == s_val]
            m1 = self.y1[self.strata1 == s_val]
            w = (m0.size + m1.size) / self.n
            total += w * (float(np.mean(m1)) - float(np.mean(m0)))
        return total

    @property
    def manski_bounds(self) -> tuple[float, float] | None:
        if self.bounds is None:
            return None
        lo, hi = self.bounds
        if self.strata0 is None or self.strata1 is None:
            e1_lo = self.p1 * float(np.mean(self.y1)) + self.p0 * lo
            e1_hi = self.p1 * float(np.mean(self.y1)) + self.p0 * hi
            e0_lo = self.p0 * float(np.mean(self.y0)) + self.p1 * lo
            e0_hi = self.p0 * float(np.mean(self.y0)) + self.p1 * hi
            return (e1_lo - e0_hi, e1_hi - e0_lo)
        b_lo = 0.0
        b_hi = 0.0
        for s_val in np.unique(self.strata0):
            sub = SampleData(
                y0=self.y0[self.strata0 == s_val],
                y1=self.y1[self.strata1 == s_val],
                bounds=self.bounds,
            )
            w = sub.n / self.n
            mb = sub.manski_bounds
            assert mb is not None
            b_lo += w * mb[0]
            b_hi += w * mb[1]
        return (b_lo, b_hi)

    @classmethod
    def from_arrays(
        cls,
        y0: ArrayLike,
        y1: ArrayLike,
        *,
        bounds: tuple[float, float] | None = None,
        strata0: ArrayLike | None = None,
        strata1: ArrayLike | None = None,
    ) -> SampleData:
        return cls(
            y0=np.asarray(y0, dtype=np.float64),
            y1=np.asarray(y1, dtype=np.float64),
            bounds=bounds,
            strata0=None if strata0 is None else np.asarray(strata0),
            strata1=None if strata1 is None else np.asarray(strata1),
        )

    @classmethod
    def from_treatment_outcome(
        cls,
        treatment: ArrayLike,
        outcome: ArrayLike,
        *,
        bounds: tuple[float, float] | None = None,
        strata: ArrayLike | None = None,
    ) -> SampleData:
        t = np.asarray(treatment)
        y = _as_clean_1d_float(outcome, "outcome")
        if t.ndim != 1 or t.shape[0] != y.shape[0]:
            raise ContractError(
                f"treatment shape {t.shape} does not match outcome length {y.shape[0]}"
            )
        uniq = set(np.unique(t).tolist())
        if not uniq.issubset({0, 1}):
            raise ContractError(
                f"treatment must contain only binary values 0/1, got {sorted(uniq, key=str)}"
            )
        mask1 = t.astype(bool)
        mask0 = ~mask1
        if not np.any(mask0) or not np.any(mask1):
            raise ContractError("Both treatment=0 and treatment=1 arms must be non-empty")
        s0 = None
        s1 = None
        if strata is not None:
            st = np.asarray(strata)
            if st.ndim != 1 or st.shape[0] != y.shape[0]:
                raise ContractError(
                    f"strata shape {st.shape} does not match outcome length {y.shape[0]}"
                )
            s0 = st[mask0]
            s1 = st[mask1]
        return cls(y0=y[mask0], y1=y[mask1], bounds=bounds, strata0=s0, strata1=s1)

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        *,
        treatment: str,
        outcome: str,
        bounds: tuple[float, float] | None = None,
        strata: str | None = None,
    ) -> SampleData:
        """Build SampleData from a pandas DataFrame (duck-typed, no hard pandas import)."""
        for col in (treatment, outcome):
            if col not in df:
                raise ContractError(f"Column {col!r} not found in DataFrame")
        st_arr = None
        if strata is not None:
            if strata not in df:
                raise ContractError(f"Strata column {strata!r} not found in DataFrame")
            st_arr = df[strata].to_numpy()
        return cls.from_treatment_outcome(
            df[treatment].to_numpy(),
            df[outcome].to_numpy(),
            bounds=bounds,
            strata=st_arr,
        )

    def to_moment_summary(self, degree: int = 4) -> MomentSummary:
        """Convert bounded SampleData into a MomentSummary of the requested degree."""
        if self.bounds is None:
            raise ContractError(
                "to_moment_summary requires explicit bounds=(low, high) on SampleData"
            )
        if self.strata0 is not None:
            raise ContractError("to_moment_summary is only defined for unstratified SampleData")
        if degree < 1:
            raise ContractError(f"degree must be >= 1, got {degree}")
        m0 = np.array([float(np.mean(self.y0**r)) for r in range(degree + 1)], dtype=np.float64)
        m1 = np.array([float(np.mean(self.y1**r)) for r in range(degree + 1)], dtype=np.float64)
        return MomentSummary.from_raw_moments(
            p0=self.p0,
            p1=self.p1,
            m0=m0,
            m1=m1,
            bounds=self.bounds,
        )


@dataclass(frozen=True)
class MomentSummary:
    """Validated bounded moment summary (point moments or Moment-DRO Chebyshev bands).

    Internally stores normalized masses (p0, p1) with p0 + p1 = 1 and shifted Chebyshev
    weighted moments on [0, 1], eliminating monomial Hilbert ill-conditioning and confining
    affine rescaling [low, high] <-> [0, 1] to this single boundary.
    """

    p0: float
    p1: float
    bounds: tuple[float, float]
    m0_unit: NDArray[np.float64]
    m1_unit: NDArray[np.float64]
    m0_cheb: NDArray[np.float64]
    m1_cheb: NDArray[np.float64]
    m0_cheb_lo: NDArray[np.float64] | None = None
    m0_cheb_hi: NDArray[np.float64] | None = None
    m1_cheb_lo: NDArray[np.float64] | None = None
    m1_cheb_hi: NDArray[np.float64] | None = None

    @property
    def degree(self) -> int:
        return int(self.m0_cheb.size - 1)

    @property
    def is_dro(self) -> bool:
        return self.m0_cheb_lo is not None

    @property
    def span(self) -> float:
        return self.bounds[1] - self.bounds[0]

    @property
    def naive_ate(self) -> float:
        return self.span * (float(self.m1_unit[1]) - float(self.m0_unit[1]))

    @property
    def manski_bounds(self) -> tuple[float, float]:
        e1_u = self.p1 * float(self.m1_unit[1])
        e0_u = self.p0 * float(self.m0_unit[1])
        # In [0, 1]: E[Y(1)] in [e1_u, e1_u + p0], E[Y(0)] in [e0_u, e0_u + p1]
        lo_u = e1_u - (e0_u + self.p1)
        hi_u = (e1_u + self.p0) - e0_u
        return (self.span * lo_u, self.span * hi_u)

    @classmethod
    def from_raw_moments(
        cls,
        *,
        m0: ArrayLike,
        m1: ArrayLike,
        bounds: tuple[float, float],
        p0: float | None = None,
        p1: float | None = None,
        n0: int | None = None,
        n1: int | None = None,
    ) -> MomentSummary:
        """Construct from conditional raw moments E[Y^r | X=0], E[Y^r | X=1] (r = 0..d)."""
        p0_v, p1_v = _resolve_masses(p0=p0, p1=p1, n0=n0, n1=n1)
        lo, hi = validate_bounds(bounds)
        m0_arr = _as_clean_1d_float(m0, "m0")
        m1_arr = _as_clean_1d_float(m1, "m1")
        if m0_arr.size != m1_arr.size:
            raise ContractError(
                f"m0 and m1 must have equal length, got {m0_arr.size} vs {m1_arr.size}"
            )
        if m0_arr.size < 2:
            raise ContractError("Moments must include at least degree 0 and 1: [1.0, mean, ...]")
        if abs(float(m0_arr[0]) - 1.0) > 1e-9 or abs(float(m1_arr[0]) - 1.0) > 1e-9:
            raise ContractError("Conditional 0th moments m0[0] and m1[0] must both be 1.0")

        u0 = affine_moments_to_unit(m0_arr, (lo, hi))
        u1 = affine_moments_to_unit(m1_arr, (lo, hi))
        validate_hausdorff_moments(u0, label="m0")
        validate_hausdorff_moments(u1, label="m1")

        c_mat = shifted_chebyshev_matrix(u0.size - 1)
        m0_cheb = p0_v * (c_mat @ u0)
        m1_cheb = p1_v * (c_mat @ u1)
        return cls(
            p0=p0_v,
            p1=p1_v,
            bounds=(lo, hi),
            m0_unit=u0,
            m1_unit=u1,
            m0_cheb=m0_cheb,
            m1_cheb=m1_cheb,
        )

    @classmethod
    def from_mean_std(
        cls,
        *,
        mean0: float,
        std0: float,
        mean1: float,
        std1: float,
        bounds: tuple[float, float],
        p0: float | None = None,
        p1: float | None = None,
        n0: int | None = None,
        n1: int | None = None,
    ) -> MomentSummary:
        """Convenience constructor from group means and standard deviations (degree 2)."""
        if std0 < 0.0 or std1 < 0.0:
            raise ContractError(f"Standard deviations must be >= 0, got std0={std0}, std1={std1}")
        m0 = [1.0, float(mean0), float(mean0) ** 2 + float(std0) ** 2]
        m1 = [1.0, float(mean1), float(mean1) ** 2 + float(std1) ** 2]
        return cls.from_raw_moments(m0=m0, m1=m1, bounds=bounds, p0=p0, p1=p1, n0=n0, n1=n1)

    @classmethod
    def from_chebyshev_bands(
        cls,
        *,
        p0: float,
        p1: float,
        bounds: tuple[float, float],
        m0_cheb_lo: ArrayLike,
        m0_cheb_hi: ArrayLike,
        m1_cheb_lo: ArrayLike,
        m1_cheb_hi: ArrayLike,
    ) -> MomentSummary:
        """Construct a Moment-DRO summary directly from weighted shifted-Chebyshev moment bands.

        Here m_k_cheb[r] bounds p_k * E[T_r(2*Y_unit - 1) | X=k] for r = 0..d,
        with r=0 pinned to exact arm masses (p0, p1).
        """
        p0_v, p1_v = _resolve_masses(p0=p0, p1=p1, n0=None, n1=None)
        lo, hi = validate_bounds(bounds)
        c0_lo = _as_clean_1d_float(m0_cheb_lo, "m0_cheb_lo")
        c0_hi = _as_clean_1d_float(m0_cheb_hi, "m0_cheb_hi")
        c1_lo = _as_clean_1d_float(m1_cheb_lo, "m1_cheb_lo")
        c1_hi = _as_clean_1d_float(m1_cheb_hi, "m1_cheb_hi")
        lens = {c0_lo.size, c0_hi.size, c1_lo.size, c1_hi.size}
        if len(lens) != 1 or c0_lo.size < 2:
            raise ContractError("All Chebyshev band arrays must have identical length >= 2")
        if np.any(c0_lo > c0_hi + 1e-12) or np.any(c1_lo > c1_hi + 1e-12):
            raise ContractError("Lower Chebyshev moment bounds must not exceed upper bounds")
        if abs(float(c0_lo[0]) - p0_v) > 1e-9 or abs(float(c0_hi[0]) - p0_v) > 1e-9:
            raise ContractError("0th weighted Chebyshev moment for arm 0 must equal p0")
        if abs(float(c1_lo[0]) - p1_v) > 1e-9 or abs(float(c1_hi[0]) - p1_v) > 1e-9:
            raise ContractError("0th weighted Chebyshev moment for arm 1 must equal p1")

        c0_mid = 0.5 * (c0_lo + c0_hi)
        c1_mid = 0.5 * (c1_lo + c1_hi)
        # Recover midpoint unit mean from T_1(2y-1) = 2y - 1 => y = (1 + T_1)/2
        u0_mid = np.zeros(c0_mid.size, dtype=np.float64)
        u1_mid = np.zeros(c1_mid.size, dtype=np.float64)
        u0_mid[0] = 1.0
        u1_mid[0] = 1.0
        u0_mid[1] = 0.5 * (1.0 + float(c0_mid[1]) / p0_v)
        u1_mid[1] = 0.5 * (1.0 + float(c1_mid[1]) / p1_v)

        return cls(
            p0=p0_v,
            p1=p1_v,
            bounds=(lo, hi),
            m0_unit=u0_mid,
            m1_unit=u1_mid,
            m0_cheb=c0_mid,
            m1_cheb=c1_mid,
            m0_cheb_lo=c0_lo,
            m0_cheb_hi=c0_hi,
            m1_cheb_lo=c1_lo,
            m1_cheb_hi=c1_hi,
        )

    def with_chebyshev_radius(self, radius: float | ArrayLike) -> MomentSummary:
        """Return a Moment-DRO summary relaxing higher Chebyshev moments (r >= 1) by +/- radius."""
        d = self.degree
        if isinstance(radius, (int, float, np.floating, np.integer)):
            r_val = float(radius)
            if not math.isfinite(r_val) or r_val < 0.0:
                raise ContractError(f"radius must be finite and >= 0, got {radius!r}")
            delta = np.full(d + 1, r_val, dtype=np.float64)
            delta[0] = 0.0
        else:
            delta = _as_clean_1d_float(radius, "radius")
            if delta.size != d + 1:
                raise ContractError(f"radius length {delta.size} must match degree + 1 = {d + 1}")
            if np.any(delta < 0.0):
                raise ContractError("radius entries must be >= 0")
            if delta[0] != 0.0:
                raise ContractError("radius[0] must be 0.0 (arm masses p0, p1 stay fixed)")

        return MomentSummary.from_chebyshev_bands(
            p0=self.p0,
            p1=self.p1,
            bounds=self.bounds,
            m0_cheb_lo=self.m0_cheb - delta,
            m0_cheb_hi=self.m0_cheb + delta,
            m1_cheb_lo=self.m1_cheb - delta,
            m1_cheb_hi=self.m1_cheb + delta,
        )


def _resolve_masses(
    *,
    p0: float | None,
    p1: float | None,
    n0: int | None,
    n1: int | None,
) -> tuple[float, float]:
    has_p = (p0 is not None) or (p1 is not None)
    has_n = (n0 is not None) or (n1 is not None)
    if has_p and has_n:
        raise ContractError("Specify either (p0, p1) or (n0, n1), not both")
    if not has_p and not has_n:
        raise ContractError("Must specify either (p0, p1) or (n0, n1)")
    if has_n:
        if n0 is None or n1 is None or n0 <= 0 or n1 <= 0:
            raise ContractError(f"n0 and n1 must both be positive integers, got n0={n0}, n1={n1}")
        tot = n0 + n1
        return n0 / tot, n1 / tot
    assert p0 is not None and p1 is not None
    p0_v, p1_v = float(p0), float(p1)
    if not (math.isfinite(p0_v) and math.isfinite(p1_v)) or p0_v <= 0.0 or p1_v <= 0.0:
        raise ContractError(f"p0 and p1 must be positive finite numbers, got ({p0}, {p1})")
    if abs(p0_v + p1_v - 1.0) > 1e-9:
        raise ContractError(f"p0 + p1 must equal 1.0, got {p0_v + p1_v}")
    return p0_v, p1_v


@dataclass(frozen=True)
class BoundResult:
    """Immutable result for a single Gamma sensitivity bound query."""

    gamma: float
    model: SensitivityModel
    engine: str
    lower: float
    upper: float
    naive_ate: float
    uncertainty: UncertaintyMode = "none"
    ci_lower: float | None = None
    ci_upper: float | None = None
    alpha: float | None = None
    manski_lower: float | None = None
    manski_upper: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def excludes(self, threshold: float = 0.0) -> bool:
        """True if the identification interval strictly excludes `threshold`."""
        return self.lower > threshold or self.upper < threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "model": self.model,
            "engine": self.engine,
            "lower": self.lower,
            "upper": self.upper,
            "width": self.width,
            "naive_ate": self.naive_ate,
            "uncertainty": self.uncertainty,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "alpha": self.alpha,
            "manski_lower": self.manski_lower,
            "manski_upper": self.manski_upper,
            "meta": self.meta,
        }


@dataclass(frozen=True)
class SensitivityCurve:
    """Immutable collection of BoundResult points across an ordered sequence of Gammas."""

    model: SensitivityModel
    engine: str
    results: tuple[BoundResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "engine": self.engine,
            "results": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True)
class CriticalGammaResult:
    """Result of critical confounding strength (breakdown Gamma*) search."""

    threshold: float
    direction: Literal["positive", "negative"]
    model: SensitivityModel
    engine: str
    gamma_critical: float | None
    status: Literal["found", "already_crossed_at_1", "exceeds_max_gamma"]
    bound_at_critical: BoundResult | None = None
    max_gamma_searched: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "direction": self.direction,
            "model": self.model,
            "engine": self.engine,
            "gamma_critical": self.gamma_critical,
            "status": self.status,
            "max_gamma_searched": self.max_gamma_searched,
            "bound_at_critical": (
                None if self.bound_at_critical is None else self.bound_at_critical.to_dict()
            ),
        }
