# causalcert

Certified causal sensitivity bounds, non-LP partial identification, and causal graph falsification in Python — built on a 100% open-source solver stack (`numpy` + native `clarabel` + `scipy`, zero `cvxpy`, zero commercial licenses).

## Architecture

| Module / Regime | Engine | Guarantees & speed |
| --- | --- | --- |
| **Module A — Raw microdata (`SampleData`)** | **$O(n \log n)$ exact piecewise-analytic CVaR** | Zero grid error, zero SDP, unbounded outcomes, discrete `strata`, exact finite-sample `dkw` & `bootstrap` CI (`~2 ms` at $n = 10{,}000$) |
| **Module A — Summary moments / Moment-DRO (`MomentSummary`)** | **Native Clarabel single-shot Chebyshev Putinar-Lukacs SOS** | Zero $\lambda$-grid search, zero $Y$-discretization, valid over *all* Borel laws on `[low, high]`, supports univariate-Lukacs Moment-DRO bands (`~15–85 ms` per $\Gamma$) |
| **Module A — Audit (`certify_bound`)** | **Zero-float rational Chebyshev Bareiss certificate** | Standalone JSON verified with pure Python stdlib (`fractions.Fraction` + integer Bareiss Sylvester minors, `-O`-safe) |
| **Module B — Non-LP causal graphs (`DiscreteTable`)** | **Universal Hall-L2 & Epigraph Min-Cost Flow SDP (Clarabel + HiGHS)** | Binary & 3-dose CTM (`ate`, `y0`, `y1`, `y2`, irreducible Pearl `pn`/`pn_cond`), `fork`/`ctm` causal falsification (detecting LP-blind incompatibilities), plus finite-sample Bonferroni-Hoeffding relaxation |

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
fals = falsify_graph(bad_fork, graph="fork")  # compatible=False while lp_compatible=True!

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
causalcert graph-bounds --table-json ctm.json --query pn --hoeffding-alpha 0.05
causalcert falsify-graph --table-json fork.json --graph fork
```
