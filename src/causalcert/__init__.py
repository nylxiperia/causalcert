"""causalcert: Certified causal sensitivity bounds and non-LP partial identification."""

from .api import (
    certify_bound,
    find_critical_gamma,
    sensitivity_bounds,
    sensitivity_curve,
    verify_certificate,
    verify_certificate_file,
)
from .domain import (
    BoundResult,
    CriticalGammaResult,
    MomentSummary,
    SampleData,
    SensitivityCurve,
)
from .exceptions import (
    CausalCertError,
    CertificationError,
    ContractError,
    InfeasibleMomentsError,
    SolverFailedError,
)
from .graphs import (
    DiscreteTable,
    FalsificationResult,
    GraphBoundResult,
    falsify_graph,
    solve_ctm_bounds,
)
from .plot import plot_sensitivity_curve

__all__ = [
    "SampleData",
    "MomentSummary",
    "BoundResult",
    "SensitivityCurve",
    "CriticalGammaResult",
    "DiscreteTable",
    "GraphBoundResult",
    "FalsificationResult",
    "sensitivity_bounds",
    "sensitivity_curve",
    "find_critical_gamma",
    "certify_bound",
    "verify_certificate",
    "verify_certificate_file",
    "solve_ctm_bounds",
    "falsify_graph",
    "plot_sensitivity_curve",
    "CausalCertError",
    "ContractError",
    "InfeasibleMomentsError",
    "SolverFailedError",
    "CertificationError",
]
__version__ = "0.2.0"
