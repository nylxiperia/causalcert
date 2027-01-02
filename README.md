# causalcert

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25758844.svg)](https://doi.org/10.5281/zenodo.25758844)
[![CI](https://github.com/nylxiperia/causalcert/actions/workflows/ci.yml/badge.svg)](https://github.com/nylxiperia/causalcert/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/causalcert.svg)](https://pypi.org/project/causalcert/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/causalcert/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nylxiperia/causalcert/blob/main/LICENSE)

**Certified causal sensitivity bounds, non-LP partial identification, and causal graph falsification in Python** — built on a 100% open-source solver stack (`numpy` + native `clarabel` + `scipy`, zero `cvxpy`, zero commercial licenses).

Accompanying the preprint [*Causal Ghosts and Fiber-Coupled Moment Relaxations for Non-Linear Partial Identification*](https://doi.org/10.5281/zenodo.25758844) (with Lean 4 formalization & rational Positivstellensatz archives on Zenodo).

![Connors RHC sensitivity curve and moment nesting](https://raw.githubusercontent.com/nylxiperia/causalcert/main/docs/rhc_sensitivity.png)

## Why `causalcert`?

Most causal sensitivity and partial-identification packages either require raw microdata, rely on coarse parameter grids, collapse independent latent confounders into a loose LP, or depend on slow spatial branch-and-bound / commercial solvers. `causalcert` targets three concrete workflows:

1. **Exact sensitivity curves & breakdown $\Gamma^*$ from raw or stratified observational data** — Computes exact global optima for **Unanchored Rosenbaum $\Gamma$** and **Tan's Marginal Sensitivity Model (MSM)** in $O(n \log n)$ via piecewise-analytic CVaR (no $\lambda$-grid search, unbounded outcomes supported, discrete covariate/propensity `strata`, plus finite-sample DKW bands and bootstrap CIs).
2. **Sensitivity bounds & zero-float audit certificates from summary statistics alone (Table 1 only)** — Have only published group means, standard deviations, sample sizes, and outcome bounds? `MomentSummary` solves a single-shot Chebyshev Putinar-Lukacs SOS conic program (with optional Moment-DRO robustness) and emits a **zero-float rational Bareiss certificate** verifiable using Python's standard library alone (`python -O -m causalcert.verify_cert`, no NumPy/SciPy/Clarabel needed to audit).
3. **Non-LP causal graph falsification & partial identification** — On confounded-treatment mediator (`ctm`) and confounded fork (`fork`) graphs, standard LPs and decoupled Level-1 SDPs are provably blind to latent independence (*Universal Marginal Blindness*). `causalcert` uses Universal Hall-L2 & Epigraph Min-Cost Flow SDPs to **falsify LP-compatible tables** and sharply bound ATEs and irreducible counterfactuals like **Pearl's Probability of Necessity (`pn`)**.

### Where it fits in the causal inference ecosystem

| Tool | Primary strength | How `causalcert` complements it |
| --- | --- | --- |
| **DoWhy / EconML** | End-to-end causal DAG workflow, CATE estimation, refuters | Use DoWhy/scikit-learn to estimate propensity scores & strata, then pass into `causalcert` for exact $O(n\log n)$ Rosenbaum/MSM curves & certified bounds |
| **sensemakr** | Omitted-variable bias in linear regression ($R^2$ parameterization) | `causalcert` makes no linear outcome assumption and works nonparametrically under odds-ratio confounding ($\Gamma$), including from summary moments only |
| **causaloptim** | Symbolic LP bounds for LP-reducible discrete DAGs (R) | `causalcert` targets the **non-LP** regime immediately beyond LP-reducible graphs (`ctm`, `fork`, irreducible `pn`) in pure Python |
| **autobounds** | General discrete SCM bounds via spatial branch-and-bound | `causalcert` avoids exponential branch-and-bound via exact Hall/Epigraph conic relaxations on a pure open-source Clarabel + HiGHS stack |

## Installation

```bash
pip install causalcert
```

Optional extras for plotting (`matplotlib`) and DataFrame helpers (`pandas`):

```bash
pip install "causalcert[plot,pandas]"
```

With `uv` or directly from GitHub `main`:

```bash
uv add causalcert
# or install latest development version:
pip install "causalcert @ git+https://github.com/nylxiperia/causalcert.git"
```

## Interactive Tutorials

Try `causalcert` directly in the browser (no local install required):

- **Observational Sensitivity Analysis (with Covariate Stratification) & Table-1-Only Certification** — [`examples/01_observational_sensitivity_and_table1.ipynb`](examples/01_observational_sensitivity_and_table1.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nylxiperia/causalcert/blob/main/examples/01_observational_sensitivity_and_table1.ipynb)
- **Non-LP Causal Graph Falsification (`fork`) & Partial Identification (`ctm`, Pearl `pn`)** — [`examples/02_non_lp_causal_graphs_and_falsification.ipynb`](examples/02_non_lp_causal_graphs_and_falsification.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nylxiperia/causalcert/blob/main/examples/02_non_lp_causal_graphs_and_falsification.ipynb)

## Quickstart

### 1. Raw or covariate-stratified observational data

```python
import numpy as np
from causalcert import (
    SampleData,
    find_critical_gamma,
    plot_sensitivity_curve,
    sensitivity_curve,
)

# Unbounded outcomes supported; pass strata=... for propensity-score or covariate bins,
# and bounds=(lo, hi) if you want finite-sample DKW bands.
rng = np.random.default_rng(0)
sample = SampleData.from_arrays(
    y0=rng.normal(10.0, 2.0, size=600),
    y1=rng.normal(12.5, 2.0, size=400),
)
# Also works directly with pandas: SampleData.from_dataframe(df, treatment="t", outcome="y", strata="ps_bin")

curve = sensitivity_curve(sample, [1.0, 1.5, 2.0, 3.0], uncertainty="bootstrap")
crit = find_critical_gamma(sample, threshold=0.0, direction="positive")
print(f"Naive ATE = {sample.naive_ate:.3f}, breakdown Gamma* = {crit.gamma_critical:.3f}")

fig, ax = plot_sensitivity_curve(curve, critical_gamma=crit)  # requires causalcert[plot]
```

### 2. Summary statistics only (Table 1) + Moment-DRO + zero-float Bareiss certificate

```python
from causalcert import MomentSummary, certify_bound, sensitivity_curve, verify_certificate

# Only need arm sizes, means, SDs, and outcome support [low, high]
summary = MomentSummary.from_mean_std(
    n0=600, n1=400,
    mean0=2 / 7, std0=(10 / (49 * 8)) ** 0.5,
    mean1=5 / 7, std1=(10 / (49 * 8)) ** 0.5,
    bounds=(0.0, 1.0),
)

# Robustify against moment estimation error via Moment-DRO Chebyshev bands
dro_curve = sensitivity_curve(summary.with_chebyshev_radius(0.01), [1.5, 3.0])

# Emit and independently verify an exact rational Positivstellensatz certificate
cert = certify_bound(summary, gamma=3.0, sense="min")
ver = verify_certificate(cert)
print(ver["verified"], ver["certified_ate_bound"])
```

### 3. Non-LP causal graph falsification (`fork`) & partial identification (`ctm`, Pearl `pn`)

```python
from causalcert import DiscreteTable, falsify_graph, solve_ctm_bounds

# Causal fork falsification: LP says compatible, Hall-L2 proves incompatibility
bad_fork = DiscreteTable.from_probabilities([0.45, 0.0, 0.0, 0.45, 0.0, 0.05, 0.05, 0.0], n_x=2)
fals = falsify_graph(bad_fork, graph="fork")
print(fals.status, "lp_compatible=", fals.lp_compatible, "violation=", round(fals.violation, 4))

# Confounded-treatment mediator (X -> M -> Y, R_M _|_ R_Y): irreducible Pearl PN with Hoeffding tolerance
ctm_tbl = DiscreteTable.from_counts([120, 40, 30, 110, 60, 80, 50, 110], n_x=2)
pn_bounds = solve_ctm_bounds(ctm_tbl, query="pn", sample_tol=ctm_tbl.hoeffding_radius(0.05))
print(f"PN bounds: [{pn_bounds.lower:.4f}, {pn_bounds.upper:.4f}] (vs LP [{pn_bounds.lp_lower:.4f}, {pn_bounds.lp_upper:.4f}])")
```

## Architecture

| Module / Regime | Engine | Mathematical scope & qualifications |
| --- | --- | --- |
| **Module A — Raw microdata (`SampleData`)** | **$O(n \log n)$ exact piecewise-analytic CVaR** | Dimensionless shift/scale-stabilized exact optimum for Unanchored Rosenbaum $\Gamma$ & Tan's MSM (zero grid, unbounded $Y$, discrete `strata`, conservative DKW bands conditional on fixed arm counts, approximate percentile bootstrap CI) |
| **Module A — Summary moments / Moment-DRO (`MomentSummary`)** | **Native Clarabel single-shot Chebyshev Putinar-Lukacs SOS** | Numerical conic outer bounds over all Borel laws on `[low, high]` matching observed moments or Moment-DRO Chebyshev bands (zero $\lambda$-grid search, zero $Y$-discretization, zero `cvxpy`) |
| **Module A — Exact Audit (`certify_bound` / `verify_cert`)** | **Zero-float rational Chebyshev Bareiss certificate** | Standalone pure-stdlib verifier (`python -m causalcert.verify_cert`, zero NumPy/SciPy/Clarabel imports, `-O`-safe) verifying exact rational Hausdorff moment feasibility, Bareiss PD pivots, and polynomial identities |
| **Module B — Non-LP causal graphs (`DiscreteTable`)** | **Universal Hall-L2 & Epigraph Min-Cost Flow SDP (Clarabel + HiGHS)** | 2-hyperedge independent-response `ctm` ($X \to M \to Y$, $R_M \perp\!\!\!\perp R_Y$, unrestricted $P(X \mid R_M, R_Y)$) for binary & 3-dose trials (`ate`, `y0`–`y2`, irreducible Pearl `pn`/`pn_cond`), plus three-state `falsify_graph` (`falsified` / `not_falsified` / `indeterminate`) for `fork` & `ctm` |

## CLI (Human & AI-Agent JSON Interface)

Every core solver is also exposed as a clean JSON-emitting CLI:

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

## Paper & Citation

`causalcert` implements the open-source algorithms from:

> Yifan Zhang (2026). **Causal Ghosts and Fiber-Coupled Moment Relaxations for Non-Linear Partial Identification: Blindness Obstructions, Universal Hall Projection, and Certified Rational SOS Bounds.** Zenodo. DOI: [10.5281/zenodo.25758844](https://doi.org/10.5281/zenodo.25758844).

The Zenodo archive also includes the complete Lean 4 formalization (`v4.37.1` + `leanchecker`, 20/20 theorems, zero `sorry`), benchmark reproduction scripts, and all 9 standalone rational Positivstellensatz certificates.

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
