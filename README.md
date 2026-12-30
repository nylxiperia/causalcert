# causalcert

Certified causal sensitivity bounds, non-LP partial identification, and causal graph falsification in Python — built on a 100% open-source solver stack (`numpy` + native `clarabel` + `scipy`, zero `cvxpy`, zero commercial licenses).

![Connors RHC sensitivity curve and moment nesting](docs/rhc_sensitivity.png)

## Architecture

| Module / Regime | Engine | Mathematical scope & qualifications |
| --- | --- | --- |
| **Module A — Raw microdata (`SampleData`)** | **$O(n \log n)$ exact piecewise-analytic CVaR** | Dimensionless shift/scale-stabilized exact optimum for Unanchored Rosenbaum $\Gamma$ & Tan's MSM (zero grid, unbounded $Y$, discrete `strata`, conservative DKW bands conditional on fixed arm counts, approximate percentile bootstrap CI) |
| **Module A — Summary moments / Moment-DRO (`MomentSummary`)** | **Native Clarabel single-shot Chebyshev Putinar-Lukacs SOS** | Numerical conic outer bounds over all Borel laws on `[low, high]` matching observed moments or Moment-DRO Chebyshev bands (zero $\lambda$-grid search, zero $Y$-discretization, zero `cvxpy`) |
| **Module A — Exact Audit (`certify_bound` / `verify_cert`)** | **Zero-float rational Chebyshev Bareiss certificate** | Standalone pure-stdlib verifier (`python -m causalcert.verify_cert`, zero NumPy/SciPy/Clarabel imports, `-O`-safe) verifying exact rational Hausdorff moment feasibility, Bareiss PD pivots, and polynomial identities |
| **Module B — Non-LP causal graphs (`DiscreteTable`)** | **Universal Hall-L2 & Epigraph Min-Cost Flow SDP (Clarabel + HiGHS)** | 2-hyperedge independent-response `ctm` ($X \to M \to Y$, $R_M \perp\!\!\!\perp R_Y$, unrestricted $P(X \mid R_M, R_Y)$) for binary & 3-dose trials (`ate`, `y0`–`y2`, irreducible Pearl `pn`/`pn_cond`), plus three-state `falsify_graph` (`falsified` / `not_falsified` / `indeterminate`) for `fork` & `ctm` |

## Quickstart

```python
import numpy as np
from causalcert import (
    DiscreteTable,
    MomentSummary,
    SampleData,
    certify_bound,
    falsify_graph,
    find_critical_gamma,
    plot_sensitivity_curve,
    sensitivity_curve,
    solve_ctm_bounds,
    verify_certificate,
)

# 1. Raw microdata (unbounded Y supported; add bounds=(lo, hi) for DKW bands)
rng = np.random.default_rng(0)
sample = SampleData.from_arrays(
    y0=rng.normal(10.0, 2.0, size=600),
    y1=rng.normal(12.5, 2.0, size=400),
)
curve = sensitivity_curve(sample, [1.0, 1.5, 2.0, 3.0], uncertainty="bootstrap")
crit = find_critical_gamma(sample, threshold=0.0, direction="positive")
fig, ax = plot_sensitivity_curve(curve, critical_gamma=crit)  # optional: pip install "causalcert[plot]"

# 2. Summary-moments-only + Moment-DRO + zero-float Bareiss certificate
summary = MomentSummary.from_mean_std(
    n0=600, n1=400,
    mean0=2 / 7, std0=(10 / (49 * 8)) ** 0.5,
    mean1=5 / 7, std1=(10 / (49 * 8)) ** 0.5,
    bounds=(0.0, 1.0),
)
dro_curve = sensitivity_curve(summary.with_chebyshev_radius(0.01), [1.5, 3.0])
cert = certify_bound(summary, gamma=3.0, sense="min")
ver = verify_certificate(cert)

# 3. Non-LP causal graph partial identification (CTM ATE / irreducible Pearl PN) & Fork falsification
bad_fork = DiscreteTable.from_probabilities([0.45, 0.0, 0.0, 0.45, 0.0, 0.05, 0.05, 0.0], n_x=2)
fals = falsify_graph(bad_fork, graph="fork")  # status="falsified" while lp_compatible=True

ctm_tbl = DiscreteTable.from_counts([120, 40, 30, 110, 60, 80, 50, 110], n_x=2)
pn_bounds = solve_ctm_bounds(ctm_tbl, query="pn", sample_tol=ctm_tbl.hoeffding_radius(0.05))
```

## CLI (Human & AI-Agent JSON Interface)

```bash
causalcert bounds --csv trial.csv --treatment x --outcome y --gamma 2.0 --uncertainty bootstrap
causalcert curve --moments-json summary.json --gammas 1,1.5,2,3,5
causalcert critical-gamma --csv trial.csv --treatment x --outcome y --threshold 0.0
causalcert certify --moments-json summary.json --gamma 3.0 --sense min --out cert.json
causalcert verify-cert cert.json
python -O -m causalcert.verify_cert cert.json  # pure Python stdlib verification
causalcert graph-bounds --table-json ctm.json --query pn --hoeffding-alpha 0.05
causalcert falsify-graph --table-json fork.json --graph fork
```
