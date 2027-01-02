# causalcert

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25758844.svg)](https://doi.org/10.5281/zenodo.25758844)
[![CI](https://github.com/nylxiperia/causalcert/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/causalcert/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/causalcert.svg)](https://pypi.org/project/causalcert/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/causalcert/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/causalcert/blob/main/LICENSE)

**Certified causal sensitivity bounds, non-LP partial identification, and causal graph falsification in Python** — built on a 100% open-source solver stack (`numpy` + native `clarabel` + `scipy`, zero `cvxpy`, zero commercial licenses).

Accompanying [*Causal Ghosts and Fiber-Coupled Moment Relaxations for Non-Linear Partial Identification*](https://doi.org/10.5281/zenodo.25758844) (with Lean 4 formalization and rational Positivstellensatz archives on Zenodo).

![Connors RHC sensitivity curve and moment nesting](https://raw.githubusercontent.com/nylxiperia/causalcert/main/docs/rhc_sensitivity.png)

## Highlights

- **Exact $O(n \log n)$ Sensitivity Curves (`SampleData`)**: Global optima for Unanchored Rosenbaum $\Gamma$ and Tan's Marginal Sensitivity Model (MSM) via piecewise-analytic CVaR — no $\lambda$-grid search, unbounded outcomes, discrete `strata`, plus DKW bands and bootstrap CIs.
- **Summary-Statistics Bounds & Zero-Float Audit Certificates (`MomentSummary`)**: Computes certified ATE bounds from published Table-1 means/SDs/bounds alone via single-shot Chebyshev Putinar-Lukacs SOS (with optional Moment-DRO), emitting exact rational Bareiss certificates verifiable using **Python's standard library alone** (`python -O -m causalcert.verify_cert`).
- **Non-LP Causal Graph Falsification & Partial Identification (`DiscreteTable`)**: Uses Universal Hall-L2 & Epigraph Min-Cost Flow SDPs to falsify LP-compatible tables on confounded forks (`fork`) and sharply bound ATEs and irreducible counterfactuals like Pearl's Probability of Necessity (`pn`) on confounded-treatment mediators (`ctm`).

| Tool | Primary strength | How `causalcert` complements it |
| --- | --- | --- |
| **DoWhy / EconML** | End-to-end DAG workflow & CATE estimation | Feed propensity strata into `causalcert` for exact $O(n\log n)$ Rosenbaum/MSM curves |
| **sensemakr** | Linear omitted-variable bias ($R^2$) | Nonparametric odds-ratio confounding ($\Gamma$), including from summary moments alone |
| **causaloptim** | Symbolic LP bounds for LP-reducible DAGs (R) | Targets the **non-LP** regime (`ctm`, `fork`, irreducible `pn`) in pure Python |
| **autobounds** | General discrete SCM bounds via branch-and-bound | Avoids exponential branch-and-bound via exact Hall/Epigraph conic relaxations |

## Installation

```bash
pip install causalcert
# Optional plotting & DataFrame helpers:
pip install "causalcert[plot,pandas]"
```

**Interactive Colab Tutorials**:
- [Observational Sensitivity & Table-1 Certification](examples/01_observational_sensitivity_and_table1.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nylxiperia/causalcert/blob/main/examples/01_observational_sensitivity_and_table1.ipynb)
- [Non-LP Causal Graph Falsification (`fork`) & Partial Identification (`ctm`, Pearl `pn`)](examples/02_non_lp_causal_graphs_and_falsification.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nylxiperia/causalcert/blob/main/examples/02_non_lp_causal_graphs_and_falsification.ipynb)

## Quickstart

### 1. Raw or stratified observational data

```python
import numpy as np
from causalcert import SampleData, find_critical_gamma, plot_sensitivity_curve, sensitivity_curve

rng = np.random.default_rng(0)
sample = SampleData.from_arrays(
    y0=rng.normal(10.0, 2.0, size=600),
    y1=rng.normal(12.5, 2.0, size=400),
)
# Also supports pandas: SampleData.from_dataframe(df, treatment="t", outcome="y", strata="ps_bin")

curve = sensitivity_curve(sample, [1.0, 1.5, 2.0, 3.0], uncertainty="bootstrap")
crit = find_critical_gamma(sample, threshold=0.0, direction="positive")
print(f"Naive ATE = {sample.naive_ate:.3f}, breakdown Gamma* = {crit.gamma_critical:.3f}")
fig, ax = plot_sensitivity_curve(curve, critical_gamma=crit)
```

### 2. Summary statistics (Table 1) + Moment-DRO + zero-float certificate

```python
from causalcert import MomentSummary, certify_bound, sensitivity_curve, verify_certificate

summary = MomentSummary.from_mean_std(
    n0=600, n1=400,
    mean0=2 / 7, std0=(10 / (49 * 8)) ** 0.5,
    mean1=5 / 7, std1=(10 / (49 * 8)) ** 0.5,
    bounds=(0.0, 1.0),
)

dro_curve = sensitivity_curve(summary.with_chebyshev_radius(0.01), [1.5, 3.0])
cert = certify_bound(summary, gamma=3.0, sense="min")
ver = verify_certificate(cert)
print(ver["verified"], ver["certified_ate_bound"])
```

### 3. Non-LP graph falsification (`fork`) & partial identification (`ctm`, Pearl `pn`)

```python
from causalcert import DiscreteTable, falsify_graph, solve_ctm_bounds

# LP says compatible; Hall-L2 proves incompatibility
bad_fork = DiscreteTable.from_probabilities([0.45, 0.0, 0.0, 0.45, 0.0, 0.05, 0.05, 0.0], n_x=2)
fals = falsify_graph(bad_fork, graph="fork")
print(fals.status, "lp_compatible=", fals.lp_compatible, "violation=", round(fals.violation, 4))

# Irreducible Pearl PN with finite-sample Hoeffding tolerance
ctm_tbl = DiscreteTable.from_counts([120, 40, 30, 110, 60, 80, 50, 110], n_x=2)
pn = solve_ctm_bounds(ctm_tbl, query="pn", sample_tol=ctm_tbl.hoeffding_radius(0.05))
print(f"PN bounds: [{pn.lower:.4f}, {pn.upper:.4f}] (vs LP [{pn.lp_lower:.4f}, {pn.lp_upper:.4f}])")
```

## Solvers & Scope

| Regime | Engine | Scope |
| --- | --- | --- |
| **Raw microdata (`SampleData`)** | $O(n \log n)$ piecewise-analytic CVaR | Unanchored Rosenbaum $\Gamma$ & Tan's MSM (unbounded $Y$, discrete `strata`, DKW bands, bootstrap CIs) |
| **Summary moments (`MomentSummary`)** | Native Clarabel Chebyshev Putinar-Lukacs SOS | Conic outer bounds over all Borel laws on `[low, high]` matching observed moments or Moment-DRO bands |
| **Exact audit (`certify_bound`)** | Pure-stdlib rational Bareiss verifier | Zero third-party imports (`python -O -m causalcert.verify_cert`), exact rational Hausdorff/PD/identity checks |
| **Non-LP graphs (`DiscreteTable`)** | Universal Hall-L2 & Epigraph SDP (Clarabel + HiGHS) | Binary & 3-dose `ctm` (`ate`, `y0`–`y2`, Pearl `pn`/`pn_cond`) and three-state `falsify_graph` for `fork` & `ctm` |

## CLI

```bash
causalcert bounds --csv trial.csv --treatment x --outcome y --gamma 2.0 --uncertainty bootstrap
causalcert curve --moments-json summary.json --gammas 1,1.5,2,3,5
causalcert critical-gamma --csv trial.csv --treatment x --outcome y --threshold 0.0
causalcert certify --moments-json summary.json --gamma 3.0 --sense min --out cert.json
python -O -m causalcert.verify_cert cert.json
causalcert graph-bounds --table-json ctm.json --query pn --hoeffding-alpha 0.05
causalcert falsify-graph --table-json fork.json --graph fork
```

## Paper & Citation

> Yifan Zhang (2026). **Causal Ghosts and Fiber-Coupled Moment Relaxations for Non-Linear Partial Identification: Blindness Obstructions, Universal Hall Projection, and Certified Rational SOS Bounds.** Zenodo. DOI: [10.5281/zenodo.25758844](https://doi.org/10.5281/zenodo.25758844).

```bibtex
@misc{zhang2026causalghosts,
  author       = {Zhang, Yifan},
  title        = {Causal Ghosts and Fiber-Coupled Moment Relaxations for Non-Linear Partial Identification: Blindness Obstructions, Universal Hall Projection, and Certified Rational SOS Bounds},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25758844},
  url          = {https://doi.org/10.5281/zenodo.25758844}
}
```

## License

MIT License — see [LICENSE](https://github.com/nylxiperia/causalcert/blob/main/LICENSE).
