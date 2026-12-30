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
    """Validate sensitivity parameter Gamma >= 1 (finite real, non-bool)."""
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.floating, np.integer)):
        raise ContractError(f"gamma must be a real number, got {type(gamma).__name__}")
    val = float(gamma)
    if not math.isfinite(val) or val < 1.0:
        raise ContractError(f"gamma must be finite and >= 1.0, got {gamma!r}")
    return val


def validate_positive_int(val: Any, name: str, *, min_value: int = 1) -> int:
    """Validate an exact non-boolean integer >= min_value."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ContractError(f"{name} must be an integer >= {min_value}, got {val!r}")
    ival = int(val)
    if ival < min_value:
        raise ContractError(f"{name} must be >= {min_value}, got {ival}")
    return ival


def validate_finite_real(val: Any, name: str) -> float:
    """Validate a finite non-boolean real scalar."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise ContractError(f"{name} must be a finite real number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ContractError(f"{name} must be finite, got {val!r}")
    return fval


def validate_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    """Validate bounded outcome interval (low, high) with low < high."""
    if len(bounds) != 2:
        raise ContractError(f"bounds must be a (low, high) 2-tuple, got length {len(bounds)}")
    lo = validate_finite_real(bounds[0], "bounds[0]")
    hi = validate_finite_real(bounds[1], "bounds[1]")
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
    """Transform conditional raw moments E[Y^r] on [low, high] to unit [0, 1] using exact Fractions.

    Using exact Fraction arithmetic prevents catastrophic float64 cancellation when |low| >> high - low.
    """
    lo_r = Fraction(float(bounds[0]))
    hi_r = Fraction(float(bounds[1]))
    span_r = hi_r - lo_r
    raw_r = [Fraction(float(v)) for v in raw_moments]
    deg = len(raw_r) - 1
    out = np.zeros(deg + 1, dtype=np.float64)
    out[0] = 1.0
    for k in range(1, deg + 1):
        acc = Fraction(0)
        for r in range(k + 1):
            acc += math.comb(k, r) * ((-lo_r) ** (k - r)) * raw_r[r]
        out[k] = float(acc / (span_r**k))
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


def _as_readonly_1d_float(arr: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        a = np.asarray(arr, dtype=np.float64)
    except Exception as exc:
        raise ContractError(f"{name}: failed to convert to float array ({exc})") from exc
    if a.ndim != 1:
        raise ContractError(f"{name} must be a 1D array, got shape {a.shape}")
    if a.size == 0:
        raise ContractError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ContractError(f"{name} contains NaN or Inf values")
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _normalize_strata_array(raw: ArrayLike, expected_len: int, name: str) -> NDArray[Any]:
    """Validate stratum labels without silent mixed-type coercion (e.g. int 1 vs str '1')."""
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ContractError(f"{name} must be 1D, got shape {raw.shape}")
        items = raw.tolist()
    else:
        raw_any: Any = raw
        try:
            items = list(raw_any)
        except TypeError as exc:
            raise ContractError(f"{name} must be a 1D sequence") from exc
    if len(items) != expected_len:
        raise ContractError(f"{name} length {len(items)} does not match expected {expected_len}")

    norm_types: set[type] = set()
    for idx, v in enumerate(items):
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            raise ContractError(f"{name}[{idx}] contains missing or non-finite stratum label")
        if isinstance(v, bool):
            norm_types.add(bool)
        elif isinstance(v, (int, np.integer)):
            norm_types.add(int)
        elif isinstance(v, (float, np.floating)):
            norm_types.add(float)
        elif isinstance(v, str):
            norm_types.add(str)
        else:
            norm_types.add(type(v))

    if len(norm_types) > 1:
        names = sorted(t.__name__ for t in norm_types)
        raise ContractError(
            f"{name} contains mixed stratum label types {names}; convert labels to a single type first"
        )
    out = np.array(items, dtype=object)
    out.setflags(write=False)
    return out


def _validate_binary_treatment_array(treatment: ArrayLike, expected_len: int) -> NDArray[np.bool_]:
    """Validate binary treatment values without truncating fractional floats (e.g. 0.99)."""
    if isinstance(treatment, np.ndarray):
        if treatment.ndim != 1:
            raise ContractError(f"treatment must be 1D, got shape {treatment.shape}")
        items = treatment.tolist()
    else:
        treat_any: Any = treatment
        try:
            items = list(treat_any)
        except TypeError as exc:
            raise ContractError("treatment must be a 1D sequence") from exc
    if len(items) != expected_len:
        raise ContractError(
            f"treatment length {len(items)} does not match outcome length {expected_len}"
        )

    mask = np.empty(expected_len, dtype=np.bool_)
    for idx, v in enumerate(items):
        if isinstance(v, (bool, np.bool_)):
            mask[idx] = bool(v)
        elif isinstance(v, (int, np.integer)):
            iv = int(v)
            if iv not in (0, 1):
                raise ContractError(f"treatment[{idx}] must be 0 or 1, got {v!r}")
            mask[idx] = iv == 1
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if not math.isfinite(fv) or fv not in (0.0, 1.0):
                raise ContractError(f"treatment[{idx}] must be exact 0 or 1, got {v!r}")
            mask[idx] = fv == 1.0
        else:
            raise ContractError(
                f"treatment[{idx}] must be binary 0/1 or bool, got {type(v).__name__} ({v!r})"
            )
    return mask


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
        y0 = _as_readonly_1d_float(self.y0, "y0")
        y1 = _as_readonly_1d_float(self.y1, "y1")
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
            s0 = _normalize_strata_array(self.strata0, int(y0.size), "strata0")
            s1 = _normalize_strata_array(self.strata1, int(y1.size), "strata1")
            t0 = type(s0[0])
            t1 = type(s1[0])
            if t0 is not t1:
                raise ContractError(
                    f"strata0 ({t0.__name__}) and strata1 ({t1.__name__}) have incompatible label types"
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

    def _grouped_strata(self) -> list[tuple[Any, NDArray[np.float64], NDArray[np.float64]]]:
        """Group stratum indices in O(n) rather than O(n * n_strata)."""
        assert self.strata0 is not None and self.strata1 is not None
        g0: dict[Any, list[int]] = {}
        g1: dict[Any, list[int]] = {}
        for idx, val in enumerate(self.strata0.tolist()):
            g0.setdefault(val, []).append(idx)
        for idx, val in enumerate(self.strata1.tolist()):
            g1.setdefault(val, []).append(idx)
        keys = sorted(g0.keys(), key=str)
        return [(k, self.y0[g0[k]], self.y1[g1[k]]) for k in keys]

    @property
    def naive_ate(self) -> float:
        if self.strata0 is None or self.strata1 is None:
            shift = min(float(np.min(self.y0)), float(np.min(self.y1)))
            return float(np.mean(self.y1 - shift) - np.mean(self.y0 - shift))
        total = 0.0
        for _k, m0, m1 in self._grouped_strata():
            w = (m0.size + m1.size) / self.n
            shift = min(float(np.min(m0)), float(np.min(m1)))
            total += w * (float(np.mean(m1 - shift)) - float(np.mean(m0 - shift)))
        return total

    @property
    def manski_bounds(self) -> tuple[float, float] | None:
        if self.bounds is None:
            return None
        lo, hi = self.bounds
        span = hi - lo
        if self.strata0 is None or self.strata1 is None:
            u0_bar = float(np.mean((self.y0 - lo) / span))
            u1_bar = float(np.mean((self.y1 - lo) / span))
            lo_u = self.p1 * u1_bar - (self.p0 * u0_bar + self.p1)
            hi_u = (self.p1 * u1_bar + self.p0) - self.p0 * u0_bar
            return (span * lo_u, span * hi_u)
        b_lo = 0.0
        b_hi = 0.0
        for _k, m0, m1 in self._grouped_strata():
            sub = SampleData(y0=m0, y1=m1, bounds=self.bounds)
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
            strata0=None
            if strata0 is None
            else _normalize_strata_array(strata0, len(np.asarray(y0)), "strata0"),
            strata1=None
            if strata1 is None
            else _normalize_strata_array(strata1, len(np.asarray(y1)), "strata1"),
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
        y = _as_readonly_1d_float(outcome, "outcome")
        mask1 = _validate_binary_treatment_array(treatment, int(y.size))
        mask0 = ~mask1
        if not np.any(mask0) or not np.any(mask1):
            raise ContractError("Both treatment=0 and treatment=1 arms must be non-empty")
        s0 = None
        s1 = None
        if strata is not None:
            st = _normalize_strata_array(strata, int(y.size), "strata")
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
        """Convert bounded SampleData into a MomentSummary by normalizing to [0, 1] before powers."""
        if self.bounds is None:
            raise ContractError(
                "to_moment_summary requires explicit bounds=(low, high) on SampleData"
            )
        if self.strata0 is not None:
            raise ContractError("to_moment_summary is only defined for unstratified SampleData")
        deg = validate_positive_int(degree, "degree", min_value=1)
        lo, hi = self.bounds
        span = hi - lo
        # Normalize to [0, 1] BEFORE exponentiation to prevent catastrophic cancellation!
        u0_samp = np.clip((self.y0 - lo) / span, 0.0, 1.0)
        u1_samp = np.clip((self.y1 - lo) / span, 0.0, 1.0)
        u0 = np.array([float(np.mean(u0_samp**r)) for r in range(deg + 1)], dtype=np.float64)
        u1 = np.array([float(np.mean(u1_samp**r)) for r in range(deg + 1)], dtype=np.float64)
        u0[0] = 1.0
        u1[0] = 1.0
        return MomentSummary._from_unit_moments(
            p0=self.p0, p1=self.p1, u0=u0, u1=u1, bounds=self.bounds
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

    def __post_init__(self) -> None:
        p0_v, p1_v = _resolve_masses(p0=self.p0, p1=self.p1, n0=None, n1=None)
        lo, hi = validate_bounds(self.bounds)
        u0 = _as_readonly_1d_float(self.m0_unit, "m0_unit")
        u1 = _as_readonly_1d_float(self.m1_unit, "m1_unit")
        c0 = _as_readonly_1d_float(self.m0_cheb, "m0_cheb")
        c1 = _as_readonly_1d_float(self.m1_cheb, "m1_cheb")
        if not (u0.size == u1.size == c0.size == c1.size) or u0.size < 2:
            raise ContractError("Moment arrays must all have equal length >= 2")
        if abs(float(c0[0]) - p0_v) > 1e-8 or abs(float(c1[0]) - p1_v) > 1e-8:
            raise ContractError("0th weighted Chebyshev moments must match (p0, p1)")

        object.__setattr__(self, "p0", p0_v)
        object.__setattr__(self, "p1", p1_v)
        object.__setattr__(self, "bounds", (lo, hi))
        object.__setattr__(self, "m0_unit", u0)
        object.__setattr__(self, "m1_unit", u1)
        object.__setattr__(self, "m0_cheb", c0)
        object.__setattr__(self, "m1_cheb", c1)

        band_fields = (self.m0_cheb_lo, self.m0_cheb_hi, self.m1_cheb_lo, self.m1_cheb_hi)
        if any(x is not None for x in band_fields):
            if not all(x is not None for x in band_fields):
                raise ContractError("All four Moment-DRO band arrays must be set together")
            c0_lo = _as_readonly_1d_float(self.m0_cheb_lo, "m0_cheb_lo")  # type: ignore[arg-type]
            c0_hi = _as_readonly_1d_float(self.m0_cheb_hi, "m0_cheb_hi")  # type: ignore[arg-type]
            c1_lo = _as_readonly_1d_float(self.m1_cheb_lo, "m1_cheb_lo")  # type: ignore[arg-type]
            c1_hi = _as_readonly_1d_float(self.m1_cheb_hi, "m1_cheb_hi")  # type: ignore[arg-type]
            if not (c0_lo.size == c0_hi.size == c1_lo.size == c1_hi.size == c0.size):
                raise ContractError("Moment-DRO band lengths must match m0_cheb length")
            if np.any(c0_lo > c0_hi + 1e-12) or np.any(c1_lo > c1_hi + 1e-12):
                raise ContractError("Lower Chebyshev moment bounds must not exceed upper bounds")
            # |T_r(u)| <= 1 on [-1, 1] => weighted moment must overlap [-p_k, p_k]
            if np.any(c0_lo > p0_v + 1e-9) or np.any(c0_hi < -p0_v - 1e-9):
                raise InfeasibleMomentsError(
                    "Arm 0 Chebyshev moment band has empty intersection with [-p0, p0]"
                )
            if np.any(c1_lo > p1_v + 1e-9) or np.any(c1_hi < -p1_v - 1e-9):
                raise InfeasibleMomentsError(
                    "Arm 1 Chebyshev moment band has empty intersection with [-p1, p1]"
                )
            object.__setattr__(self, "m0_cheb_lo", c0_lo)
            object.__setattr__(self, "m0_cheb_hi", c0_hi)
            object.__setattr__(self, "m1_cheb_lo", c1_lo)
            object.__setattr__(self, "m1_cheb_hi", c1_hi)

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
        """Conservative Manski bounds accounting for first-moment uncertainty when `is_dro=True`."""
        if self.is_dro:
            assert (
                self.m0_cheb_lo is not None
                and self.m0_cheb_hi is not None
                and self.m1_cheb_lo is not None
                and self.m1_cheb_hi is not None
            )
            u0_lo = max(0.0, min(1.0, 0.5 * (1.0 + float(self.m0_cheb_lo[1]) / self.p0)))
            u0_hi = max(0.0, min(1.0, 0.5 * (1.0 + float(self.m0_cheb_hi[1]) / self.p0)))
            u1_lo = max(0.0, min(1.0, 0.5 * (1.0 + float(self.m1_cheb_lo[1]) / self.p1)))
            u1_hi = max(0.0, min(1.0, 0.5 * (1.0 + float(self.m1_cheb_hi[1]) / self.p1)))
            lo_u = self.p1 * u1_lo - (self.p0 * u0_hi + self.p1)
            hi_u = (self.p1 * u1_hi + self.p0) - self.p0 * u0_lo
            return (self.span * lo_u, self.span * hi_u)
        e1_u = self.p1 * float(self.m1_unit[1])
        e0_u = self.p0 * float(self.m0_unit[1])
        lo_u = e1_u - (e0_u + self.p1)
        hi_u = (e1_u + self.p0) - e0_u
        return (self.span * lo_u, self.span * hi_u)

    @classmethod
    def _from_unit_moments(
        cls,
        *,
        p0: float,
        p1: float,
        u0: NDArray[np.float64],
        u1: NDArray[np.float64],
        bounds: tuple[float, float],
    ) -> MomentSummary:
        validate_hausdorff_moments(u0, label="m0")
        validate_hausdorff_moments(u1, label="m1")
        c_mat = shifted_chebyshev_matrix(u0.size - 1)
        m0_cheb = p0 * (c_mat @ u0)
        m1_cheb = p1 * (c_mat @ u1)
        return cls(
            p0=p0,
            p1=p1,
            bounds=bounds,
            m0_unit=u0,
            m1_unit=u1,
            m0_cheb=m0_cheb,
            m1_cheb=m1_cheb,
        )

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
        m0_arr = _as_readonly_1d_float(m0, "m0")
        m1_arr = _as_readonly_1d_float(m1, "m1")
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
        return cls._from_unit_moments(p0=p0_v, p1=p1_v, u0=u0, u1=u1, bounds=(lo, hi))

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
        """Convenience constructor from group means and standard deviations (degree 2).

        Directly normalizes mean and std to unit [0, 1] coordinates to avoid large-shift cancellation.
        """
        p0_v, p1_v = _resolve_masses(p0=p0, p1=p1, n0=n0, n1=n1)
        lo, hi = validate_bounds(bounds)
        m0_v = validate_finite_real(mean0, "mean0")
        s0_v = validate_finite_real(std0, "std0")
        m1_v = validate_finite_real(mean1, "mean1")
        s1_v = validate_finite_real(std1, "std1")
        if s0_v < 0.0 or s1_v < 0.0:
            raise ContractError(f"Standard deviations must be >= 0, got std0={s0_v}, std1={s1_v}")
        span = hi - lo
        mu0_u = (m0_v - lo) / span
        sd0_u = s0_v / span
        mu1_u = (m1_v - lo) / span
        sd1_u = s1_v / span
        u0 = np.array([1.0, mu0_u, mu0_u * mu0_u + sd0_u * sd0_u], dtype=np.float64)
        u1 = np.array([1.0, mu1_u, mu1_u * mu1_u + sd1_u * sd1_u], dtype=np.float64)
        return cls._from_unit_moments(p0=p0_v, p1=p1_v, u0=u0, u1=u1, bounds=(lo, hi))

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
        """Construct a Moment-DRO summary directly from weighted shifted-Chebyshev moment bands."""
        p0_v, p1_v = _resolve_masses(p0=p0, p1=p1, n0=None, n1=None)
        lo, hi = validate_bounds(bounds)
        c0_lo = _as_readonly_1d_float(m0_cheb_lo, "m0_cheb_lo")
        c0_hi = _as_readonly_1d_float(m0_cheb_hi, "m0_cheb_hi")
        c1_lo = _as_readonly_1d_float(m1_cheb_lo, "m1_cheb_lo")
        c1_hi = _as_readonly_1d_float(m1_cheb_hi, "m1_cheb_hi")
        lens = {c0_lo.size, c0_hi.size, c1_lo.size, c1_hi.size}
        if len(lens) != 1 or c0_lo.size < 2:
            raise ContractError("All Chebyshev band arrays must have identical length >= 2")
        if abs(float(c0_lo[0]) - p0_v) > 1e-9 or abs(float(c0_hi[0]) - p0_v) > 1e-9:
            raise ContractError("0th weighted Chebyshev moment for arm 0 must equal p0")
        if abs(float(c1_lo[0]) - p1_v) > 1e-9 or abs(float(c1_hi[0]) - p1_v) > 1e-9:
            raise ContractError("0th weighted Chebyshev moment for arm 1 must equal p1")

        c0_mid = 0.5 * (c0_lo + c0_hi)
        c1_mid = 0.5 * (c1_lo + c1_hi)
        u0_mid = np.zeros(c0_mid.size, dtype=np.float64)
        u1_mid = np.zeros(c1_mid.size, dtype=np.float64)
        u0_mid[0] = 1.0
        u1_mid[0] = 1.0
        u0_mid[1] = max(0.0, min(1.0, 0.5 * (1.0 + float(c0_mid[1]) / p0_v)))
        u1_mid[1] = max(0.0, min(1.0, 0.5 * (1.0 + float(c1_mid[1]) / p1_v)))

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
        if isinstance(radius, bool):
            raise ContractError("radius must be a non-negative real number or array, not bool")
        if isinstance(radius, (int, float, np.floating, np.integer)):
            r_val = float(radius)
            if not math.isfinite(r_val) or r_val < 0.0:
                raise ContractError(f"radius must be finite and >= 0, got {radius!r}")
            delta = np.full(d + 1, r_val, dtype=np.float64)
            delta[0] = 0.0
        else:
            delta = _as_readonly_1d_float(radius, "radius")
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
        if n0 is None or n1 is None:
            raise ContractError("Both n0 and n1 must be provided together")
        n0_i = validate_positive_int(n0, "n0", min_value=1)
        n1_i = validate_positive_int(n1, "n1", min_value=1)
        tot = n0_i + n1_i
        return n0_i / tot, n1_i / tot
    if p0 is None or p1 is None:
        raise ContractError("Both p0 and p1 must be provided together")
    p0_v = validate_finite_real(p0, "p0")
    p1_v = validate_finite_real(p1, "p1")
    if p0_v <= 0.0 or p1_v <= 0.0:
        raise ContractError(f"p0 and p1 must be positive finite numbers, got ({p0}, {p1})")
    if abs(p0_v + p1_v - 1.0) > 1e-9:
        raise ContractError(f"p0 + p1 must equal 1.0, got {p0_v + p1_v}")
    return p0_v, p1_v


@dataclass(frozen=True)
class BoundResult:
    """Immutable numerical result for a single Gamma sensitivity bound query."""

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

    def excludes(self, threshold: float = 0.0, *, tol: float = 0.0) -> bool:
        """True if the numerical identification interval clears `threshold` by more than `tol`.

        Note: for floating-point conic solver results near the boundary, pass a positive
        safety margin `tol` or use `certify_bound(...)` for exact rational proof of exclusion.
        """
        t_val = validate_finite_real(threshold, "threshold")
        tol_v = validate_finite_real(tol, "tol")
        if tol_v < 0.0:
            raise ContractError(f"tol must be >= 0, got {tol}")
        return self.lower > t_val + tol_v or self.upper < t_val - tol_v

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
