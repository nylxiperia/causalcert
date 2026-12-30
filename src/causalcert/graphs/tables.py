"""Domain models for discrete observational contingency tables and non-LP causal graph results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..exceptions import ContractError

GraphKind = Literal["ctm", "fork"]
CTMQuery = Literal["ate", "y1", "y0", "pn", "pn_cond", "y2", "ate_2_0", "ate_1_0", "ate_2_1"]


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
        if self.n_x not in (2, 3):
            raise ContractError(f"n_x must be 2 or 3, got {self.n_x}")
        p = np.asarray(self.probs, dtype=np.float64)
        expected = 4 * self.n_x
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
        object.__setattr__(self, "probs", p_clean)

        if self.n_samples is not None and self.n_samples <= 0:
            raise ContractError(f"n_samples must be positive, got {self.n_samples}")

    @property
    def n_cells(self) -> int:
        return 4 * self.n_x

    def hoeffding_radius(self, alpha: float = 0.05) -> float:
        """Simultaneous L-inf Bonferroni-Hoeffding confidence radius across all 4*n_x cells."""
        if self.n_samples is None:
            raise ContractError(
                "hoeffding_radius requires sample size n_samples (construct via from_counts / from_arrays)"
            )
        if not (0.0 < alpha < 1.0):
            raise ContractError(f"alpha must be in (0, 1), got {alpha}")
        m = self.n_cells
        return math.sqrt(math.log(2.0 * m / alpha) / (2.0 * self.n_samples))

    @classmethod
    def from_probabilities(cls, probs: ArrayLike, *, n_x: int = 2) -> DiscreteTable:
        return cls(probs=np.asarray(probs, dtype=np.float64), n_x=n_x)

    @classmethod
    def from_counts(cls, counts: ArrayLike, *, n_x: int = 2) -> DiscreteTable:
        c = np.asarray(counts, dtype=np.int64)
        expected = 4 * n_x
        if c.ndim != 1 or c.size != expected:
            raise ContractError(f"counts must be 1D of length {expected}, got shape {c.shape}")
        if np.any(c < 0):
            raise ContractError("counts must be nonnegative integers")
        total = int(np.sum(c))
        if total <= 0:
            raise ContractError("counts must have strictly positive total")
        return cls(probs=c.astype(np.float64) / total, n_x=n_x, n_samples=total, counts=c.copy())

    @classmethod
    def from_arrays(
        cls,
        x: ArrayLike,
        m: ArrayLike,
        y: ArrayLike,
        *,
        n_x: int | None = None,
    ) -> DiscreteTable:
        xa = np.asarray(x, dtype=np.int64)
        ma = np.asarray(m, dtype=np.int64)
        ya = np.asarray(y, dtype=np.int64)
        if xa.ndim != 1 or ma.ndim != 1 or ya.ndim != 1:
            raise ContractError("x, m, y must all be 1D arrays")
        if not (xa.size == ma.size == ya.size) or xa.size == 0:
            raise ContractError("x, m, y must be non-empty arrays of equal length")
        if not set(np.unique(ma).tolist()).issubset({0, 1}):
            raise ContractError("mediator m must be binary {0, 1}")
        if not set(np.unique(ya).tolist()).issubset({0, 1}):
            raise ContractError("outcome y must be binary {0, 1}")
        max_x = int(np.max(xa))
        min_x = int(np.min(xa))
        if min_x < 0:
            raise ContractError("treatment x values must be >= 0")
        inferred_nx = max(2, max_x + 1) if n_x is None else n_x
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
        return max(0.0, 100.0 * (self.lp_width - self.width) / self.lp_width)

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
    """Result of testing whether an observational table is compatible with a non-LP causal graph."""

    graph: GraphKind
    compatible: bool
    violation: float
    lp_compatible: bool
    sample_tol: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph,
            "compatible": self.compatible,
            "violation": self.violation,
            "lp_compatible": self.lp_compatible,
            "sample_tol": self.sample_tol,
            "meta": self.meta,
        }
