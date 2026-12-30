"""Domain models for discrete observational contingency tables and non-LP causal graph results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..domain import validate_finite_real, validate_positive_int
from ..exceptions import ContractError

GraphKind = Literal["ctm", "fork"]
CTMQuery = Literal["ate", "y1", "y0", "pn", "pn_cond", "y2", "ate_2_0", "ate_1_0", "ate_2_1"]
FalsificationStatus = Literal["falsified", "not_falsified", "indeterminate"]


def _validate_exact_int_1d(arr: ArrayLike, name: str, *, min_value: int = 0) -> NDArray[np.int64]:
    """Validate 1D array contains ONLY exact non-boolean integers >= min_value (rejects 1.9, NaN, bool)."""
    if isinstance(arr, np.ndarray):
        if arr.ndim != 1:
            raise ContractError(f"{name} must be 1D, got shape {arr.shape}")
        items = arr.tolist()
    else:
        arr_any: Any = arr
        try:
            items = list(arr_any)
        except TypeError as exc:
            raise ContractError(f"{name} must be a 1D sequence") from exc
    if not items:
        raise ContractError(f"{name} must be non-empty")

    out = np.empty(len(items), dtype=np.int64)
    for idx, v in enumerate(items):
        if isinstance(v, (bool, np.bool_)):
            raise ContractError(f"{name}[{idx}] must be an integer, not bool ({v!r})")
        if isinstance(v, (int, np.integer)):
            iv = int(v)
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if not math.isfinite(fv) or not fv.is_integer():
                raise ContractError(f"{name}[{idx}] must be an exact integer, got {v!r}")
            iv = int(fv)
        else:
            raise ContractError(f"{name}[{idx}] must be an integer, got {type(v).__name__} ({v!r})")
        if iv < min_value:
            raise ContractError(f"{name}[{idx}] must be >= {min_value}, got {iv}")
        out[idx] = iv
    return out


@dataclass(frozen=True)
class DiscreteTable:
    """Validated discrete observational distribution P(X, M, Y) for non-LP causal graphs.

    Ordering convention: flattened lexicographic order `(x, m, y)` for
    `x in 0..n_x-1`, `m in {0, 1}`, `y in {0, 1}`, giving `4 * n_x` entries.
    """

    probs: NDArray[np.float64]
    n_x: int
    n_samples: int | None = None
    counts: NDArray[np.int64] | None = None

    def __post_init__(self) -> None:
        nx = validate_positive_int(self.n_x, "n_x", min_value=2)
        if nx not in (2, 3):
            raise ContractError(f"n_x must be 2 or 3, got {nx}")
        object.__setattr__(self, "n_x", nx)

        p = np.asarray(self.probs, dtype=np.float64)
        expected = 4 * nx
        if p.ndim != 1 or p.size != expected:
            raise ContractError(
                f"probs must be 1D of length {expected} (4 * n_x), got shape {p.shape}"
            )
        if not np.all(np.isfinite(p)) or np.any(p < -1e-12):
            raise ContractError("probs must be finite and nonnegative")
        total = float(np.sum(p))
        if abs(total - 1.0) > 1e-6:
            raise ContractError(f"probs must sum to 1.0, got {total:.8f}")
        p_clean = np.clip(p, 0.0, 1.0)
        p_clean /= float(np.sum(p_clean))
        p_clean.setflags(write=False)
        object.__setattr__(self, "probs", p_clean)

        if self.n_samples is not None:
            ns = validate_positive_int(self.n_samples, "n_samples", min_value=1)
            object.__setattr__(self, "n_samples", ns)

        if self.counts is not None:
            c_arr = _validate_exact_int_1d(self.counts, "counts", min_value=0)
            if c_arr.size != expected:
                raise ContractError(f"counts must have length {expected}, got {c_arr.size}")
            c_arr.setflags(write=False)
            object.__setattr__(self, "counts", c_arr)

    @property
    def n_cells(self) -> int:
        return 4 * self.n_x

    def hoeffding_radius(self, alpha: float = 0.05) -> float:
        """Simultaneous L-inf Bonferroni-Hoeffding confidence radius across all 4*n_x cells."""
        if self.n_samples is None:
            raise ContractError(
                "hoeffding_radius requires sample size n_samples (construct via from_counts / from_arrays)"
            )
        alpha_v = validate_finite_real(alpha, "alpha")
        if not (0.0 < alpha_v < 1.0):
            raise ContractError(f"alpha must be in (0, 1), got {alpha}")
        m = self.n_cells
        return math.sqrt((math.log(2.0 * m) - math.log(alpha_v)) / (2.0 * self.n_samples))

    @classmethod
    def from_probabilities(cls, probs: ArrayLike, *, n_x: int = 2) -> DiscreteTable:
        return cls(probs=np.asarray(probs, dtype=np.float64), n_x=n_x)

    @classmethod
    def from_counts(cls, counts: ArrayLike, *, n_x: int = 2) -> DiscreteTable:
        nx = validate_positive_int(n_x, "n_x", min_value=2)
        c = _validate_exact_int_1d(counts, "counts", min_value=0)
        expected = 4 * nx
        if c.size != expected:
            raise ContractError(f"counts must be 1D of length {expected}, got {c.size}")
        total = int(np.sum(c))
        if total <= 0:
            raise ContractError("counts must have strictly positive total")
        return cls(probs=c.astype(np.float64) / total, n_x=nx, n_samples=total, counts=c)

    @classmethod
    def from_arrays(
        cls,
        x: ArrayLike,
        m: ArrayLike,
        y: ArrayLike,
        *,
        n_x: int | None = None,
    ) -> DiscreteTable:
        xa = _validate_exact_int_1d(x, "x", min_value=0)
        ma = _validate_exact_int_1d(m, "m", min_value=0)
        ya = _validate_exact_int_1d(y, "y", min_value=0)
        if not (xa.size == ma.size == ya.size):
            raise ContractError("x, m, y must be arrays of equal length")
        if int(np.max(ma)) > 1:
            raise ContractError("mediator m must be binary {0, 1}")
        if int(np.max(ya)) > 1:
            raise ContractError("outcome y must be binary {0, 1}")
        max_x = int(np.max(xa))
        inferred_nx = (
            max(2, max_x + 1) if n_x is None else validate_positive_int(n_x, "n_x", min_value=2)
        )
        if inferred_nx not in (2, 3) or max_x >= inferred_nx:
            raise ContractError(
                f"treatment x values must lie in 0..{inferred_nx - 1} (n_x in {{2, 3}})"
            )

        counts = np.zeros(4 * inferred_nx, dtype=np.int64)
        flat_idx = xa * 4 + ma * 2 + ya
        np.add.at(counts, flat_idx, 1)
        return cls.from_counts(counts, n_x=inferred_nx)

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        *,
        treatment: str,
        mediator: str,
        outcome: str,
        n_x: int | None = None,
    ) -> DiscreteTable:
        for col in (treatment, mediator, outcome):
            if col not in df:
                raise ContractError(f"Column {col!r} not found in DataFrame")
        return cls.from_arrays(
            df[treatment].to_numpy(),
            df[mediator].to_numpy(),
            df[outcome].to_numpy(),
            n_x=n_x,
        )


@dataclass(frozen=True)
class GraphBoundResult:
    """Partial identification interval for a non-LP causal graph query."""

    graph: GraphKind
    query: str
    method: str
    lower: float
    upper: float
    lp_lower: float
    lp_upper: float
    sample_tol: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def lp_width(self) -> float:
        return self.lp_upper - self.lp_lower

    @property
    def lp_width_reduction_pct(self) -> float:
        if self.lp_width <= 1e-12:
            return 0.0
        return 100.0 * (self.lp_width - self.width) / self.lp_width

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph,
            "query": self.query,
            "method": self.method,
            "lower": self.lower,
            "upper": self.upper,
            "width": self.width,
            "lp_lower": self.lp_lower,
            "lp_upper": self.lp_upper,
            "lp_width": self.lp_width,
            "lp_width_reduction_pct": round(self.lp_width_reduction_pct, 2),
            "sample_tol": self.sample_tol,
            "meta": self.meta,
        }


@dataclass(frozen=True)
class FalsificationResult:
    """Result of testing a Level-2 Hall relaxation for compatibility with a non-LP causal graph.

    - `status == "falsified"` (`compatible == False`): Hall-L2 relaxation is primal-infeasible at
      `sample_tol + tol_compatible`, with proven infeasible bracket lower bound `violation_lower`.
    - `status == "not_falsified"` (`compatible == True`): Hall-L2 relaxation is feasible at
      `sample_tol + tol_compatible` (necessary condition; does not construct an explicit SCM witness).
    - `status == "indeterminate"` (`compatible is None`): solver failed or returned reduced accuracy;
      incompatibility is NOT claimed.
    """

    graph: GraphKind
    status: FalsificationStatus
    compatible: bool | None
    violation: float
    violation_lower: float
    violation_upper: float
    lp_compatible: bool
    sample_tol: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph,
            "status": self.status,
            "compatible": self.compatible,
            "violation": self.violation,
            "violation_lower": self.violation_lower,
            "violation_upper": self.violation_upper,
            "lp_compatible": self.lp_compatible,
            "sample_tol": self.sample_tol,
            "meta": self.meta,
        }
