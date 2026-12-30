"""Thin JSON CLI entrypoint for both human users and AI agents."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from .api import (
    certify_bound,
    find_critical_gamma,
    sensitivity_bounds,
    sensitivity_curve,
    verify_certificate_file,
)
from .domain import MomentSummary, SampleData
from .exceptions import CausalCertError, ContractError
from .graphs import DiscreteTable, falsify_graph, solve_ctm_bounds


def _parse_bounds_arg(raw: str | None) -> tuple[float, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ContractError(f"--bounds must be 'low,high', got {raw!r}")
    return (float(parts[0]), float(parts[1]))


def _load_csv_sample(
    path: str,
    treatment_col: str,
    outcome_col: str,
    *,
    bounds: tuple[float, float] | None,
    strata_col: str | None,
) -> SampleData:
    p = Path(path)
    if not p.is_file():
        raise ContractError(f"CSV file not found: {path}")
    t_vals: list[int] = []
    y_vals: list[float] = []
    s_vals: list[str] = []
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ContractError(f"CSV file has no header: {path}")
        for col in (treatment_col, outcome_col):
            if col not in reader.fieldnames:
                raise ContractError(f"Column {col!r} not found in CSV header {reader.fieldnames}")
        if strata_col is not None and strata_col not in reader.fieldnames:
            raise ContractError(f"Strata column {strata_col!r} not found in CSV header")
        for row_idx, row in enumerate(reader, start=2):
            try:
                t_raw = row[treatment_col].strip()
                t_int = int(float(t_raw))
                if t_int not in (0, 1):
                    raise ContractError(f"Row {row_idx}: treatment must be 0 or 1, got {t_raw!r}")
                t_vals.append(t_int)
                y_vals.append(float(row[outcome_col]))
                if strata_col is not None:
                    s_vals.append(row[strata_col])
            except CausalCertError:
                raise
            except Exception as exc:
                raise ContractError(
                    f"Row {row_idx}: failed to parse numeric fields ({exc})"
                ) from exc
    return SampleData.from_treatment_outcome(
        t_vals,
        y_vals,
        bounds=bounds,
        strata=s_vals if strata_col is not None else None,
    )


def _load_moments_json(path: str) -> MomentSummary:
    p = Path(path)
    if not p.is_file():
        raise ContractError(f"Moments JSON file not found: {path}")
    spec: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    if "bounds" not in spec or len(spec["bounds"]) != 2:
        raise ContractError("Moments JSON must define bounds: [low, high]")
    bounds = (float(spec["bounds"][0]), float(spec["bounds"][1]))
    if "mean0" in spec and "std0" in spec:
        summary = MomentSummary.from_mean_std(
            mean0=float(spec["mean0"]),
            std0=float(spec["std0"]),
            mean1=float(spec["mean1"]),
            std1=float(spec["std1"]),
            bounds=bounds,
            p0=spec.get("p0"),
            p1=spec.get("p1"),
            n0=spec.get("n0"),
            n1=spec.get("n1"),
        )
    elif "m0" in spec and "m1" in spec:
        summary = MomentSummary.from_raw_moments(
            m0=spec["m0"],
            m1=spec["m1"],
            bounds=bounds,
            p0=spec.get("p0"),
            p1=spec.get("p1"),
            n0=spec.get("n0"),
            n1=spec.get("n1"),
        )
    else:
        raise ContractError(
            "Moments JSON must provide either (mean0, std0, mean1, std1) or (m0, m1)"
        )
    if "chebyshev_radius" in spec and spec["chebyshev_radius"] is not None:
        summary = summary.with_chebyshev_radius(spec["chebyshev_radius"])
    return summary


def _load_table_json(path: str) -> DiscreteTable:
    p = Path(path)
    if not p.is_file():
        raise ContractError(f"Table JSON file not found: {path}")
    spec: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    n_x = int(spec.get("n_x", 2))
    if "counts" in spec:
        return DiscreteTable.from_counts(spec["counts"], n_x=n_x)
    if "probs" in spec:
        return DiscreteTable.from_probabilities(spec["probs"], n_x=n_x)
    raise ContractError("Table JSON must provide either 'counts' or 'probs'")


def _load_input(args: argparse.Namespace) -> SampleData | MomentSummary:
    has_csv = args.csv is not None
    has_mom = args.moments_json is not None
    if has_csv == has_mom:
        raise ContractError("Provide exactly one of --csv or --moments-json")
    if has_csv:
        if not args.treatment or not args.outcome:
            raise ContractError("--csv requires both --treatment and --outcome column names")
        return _load_csv_sample(
            args.csv,
            args.treatment,
            args.outcome,
            bounds=_parse_bounds_arg(args.bounds),
            strata_col=args.strata,
        )
    return _load_moments_json(args.moments_json)


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--csv", help="Path to CSV microdata file")
    p.add_argument("--treatment", help="Binary treatment column name (0/1)")
    p.add_argument("--outcome", help="Continuous outcome column name")
    p.add_argument("--strata", help="Optional discrete strata column name")
    p.add_argument("--bounds", help="Optional outcome support bounds 'low,high'")
    p.add_argument("--moments-json", help="Path to moment summary JSON file")
    p.add_argument("--model", choices=["rosenbaum", "msm"], default="rosenbaum")
    p.add_argument("--uncertainty", choices=["none", "dkw", "bootstrap"], default="none")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--n-bootstrap", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deg-lam", type=int, default=4)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="causalcert",
        description="Certified causal sensitivity bounds (exact empirical CVaR + Putinar-Lukacs SOS)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_b = sub.add_parser("bounds", help="Compute sensitivity bounds at one Gamma")
    _add_data_args(p_b)
    p_b.add_argument("--gamma", type=float, required=True)

    p_c = sub.add_parser("curve", help="Compute sensitivity curve across comma-separated Gammas")
    _add_data_args(p_c)
    p_c.add_argument("--gammas", required=True, help="Comma-separated Gammas, e.g. 1,1.5,2,3,5")

    p_g = sub.add_parser(
        "critical-gamma", help="Find breakdown Gamma* where bound crosses threshold"
    )
    _add_data_args(p_g)
    p_g.add_argument("--threshold", type=float, default=0.0)
    p_g.add_argument("--direction", choices=["positive", "negative"], default="positive")
    p_g.add_argument("--max-gamma", type=float, default=100.0)
    p_g.add_argument("--tol", type=float, default=1e-4)

    p_cert = sub.add_parser(
        "certify", help="Generate and verify a zero-float rational Bareiss certificate"
    )
    p_cert.add_argument("--moments-json", required=True)
    p_cert.add_argument("--gamma", type=float, required=True)
    p_cert.add_argument("--sense", choices=["min", "max"], default="min")
    p_cert.add_argument("--deg-lam", type=int, default=3)
    p_cert.add_argument("--out", required=True, help="Output path for JSON certificate")

    p_ver = sub.add_parser(
        "verify-cert", help="Independently verify a rational Bareiss JSON certificate"
    )
    p_ver.add_argument("cert_path", help="Path to JSON certificate file")

    p_gb = sub.add_parser(
        "graph-bounds", help="Compute non-LP partial identification bounds on CTM graphs"
    )
    p_gb.add_argument("--table-json", required=True, help="JSON with probs or counts and n_x")
    p_gb.add_argument(
        "--query",
        choices=["ate", "y1", "y0", "pn", "pn_cond", "y2", "ate_2_0", "ate_1_0", "ate_2_1"],
        default="ate",
    )
    p_gb.add_argument("--sample-tol", type=float, default=0.0)
    p_gb.add_argument(
        "--hoeffding-alpha",
        type=float,
        default=None,
        help="Optional finite-sample Bonferroni-Hoeffding alpha (requires counts in table JSON)",
    )

    p_fg = sub.add_parser(
        "falsify-graph", help="Test observational table compatibility with a non-LP causal graph"
    )
    p_fg.add_argument("--table-json", required=True, help="JSON with probs or counts (n_x=2)")
    p_fg.add_argument("--graph", choices=["fork", "ctm"], default="fork")
    p_fg.add_argument("--sample-tol", type=float, default=0.0)
    p_fg.add_argument("--hoeffding-alpha", type=float, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "bounds":
            data = _load_input(args)
            res = sensitivity_bounds(
                data,
                args.gamma,
                model=args.model,
                uncertainty=args.uncertainty,
                alpha=args.alpha,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                deg_lam=args.deg_lam,
            )
            print(json.dumps(res.to_dict(), indent=2))
            return 0

        if args.command == "curve":
            data = _load_input(args)
            gammas = [float(x.strip()) for x in args.gammas.split(",") if x.strip()]
            res_c = sensitivity_curve(
                data,
                gammas,
                model=args.model,
                uncertainty=args.uncertainty,
                alpha=args.alpha,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                deg_lam=args.deg_lam,
            )
            print(json.dumps(res_c.to_dict(), indent=2))
            return 0

        if args.command == "critical-gamma":
            data = _load_input(args)
            res_g = find_critical_gamma(
                data,
                threshold=args.threshold,
                direction=args.direction,
                model=args.model,
                uncertainty=args.uncertainty,
                alpha=args.alpha,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                deg_lam=args.deg_lam,
                max_gamma=args.max_gamma,
                tol=args.tol,
            )
            print(json.dumps(res_g.to_dict(), indent=2))
            return 0

        if args.command == "certify":
            summary = _load_moments_json(args.moments_json)
            cert = certify_bound(summary, args.gamma, sense=args.sense, deg_lam=args.deg_lam)
            out_path = Path(args.out)
            out_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")
            print(
                json.dumps(
                    {
                        "ok": True,
                        "out": str(out_path),
                        "sense": cert["sense"],
                        "certified_ate_bound_rat": cert["certified_ate_bound_rat"],
                        "certified_ate_bound_float": cert["certified_ate_bound_float"],
                        "gen_sec": cert["gen_sec"],
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "verify-cert":
            ver = verify_certificate_file(args.cert_path)
            print(json.dumps(ver, indent=2))
            return 0

        if args.command in ("graph-bounds", "falsify-graph"):
            table = _load_table_json(args.table_json)
            tol = args.sample_tol
            if args.hoeffding_alpha is not None:
                tol = max(tol, table.hoeffding_radius(args.hoeffding_alpha))
            if args.command == "graph-bounds":
                res_gb = solve_ctm_bounds(table, query=args.query, sample_tol=tol)
                print(json.dumps(res_gb.to_dict(), indent=2))
                return 0
            res_fg = falsify_graph(table, graph=args.graph, sample_tol=tol)
            print(json.dumps(res_fg.to_dict(), indent=2))
            return 0

        raise ContractError(f"Unknown command: {args.command}")
    except ContractError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2
    except CausalCertError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
