"""Structured exception hierarchy for causalcert."""

from __future__ import annotations


class CausalCertError(Exception):
    """Base exception for all causalcert failures."""


class ContractError(CausalCertError, ValueError):
    """Raised when caller inputs violate documented mathematical or API contracts."""


class InfeasibleMomentsError(ContractError):
    """Raised when provided moments cannot be realized by any Borel law on the declared support."""


class SolverFailedError(CausalCertError, RuntimeError):
    """Raised when the conic solver fails to reach a certified optimal status."""


class CertificationError(CausalCertError, ValueError):
    """Raised when exact rational Bareiss certificate generation or verification fails."""
