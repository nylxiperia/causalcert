"""Thin JSON CLI entrypoint for both human users and AI agents."""

from __future__ import annotations

import argparse
import csv
import json
import math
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


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, allow_nan=False)


def _parse_bounds_arg(raw: str | None) -> tuple[float, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ContractError(f"--bounds must be 'low,high', got {raw!r}")
    try:
        return (float(parts[0]), float(parts[1]))
    except ValueError as exc:
        raise ContractError(f"--bounds must contain two numbers, got {raw!r}") from exc


def _parse_exact_binary_token(raw: str, row_idx: int) -> int:
    s = raw.strip()
    if s in ("0", "1"):
        return int(s)
    try:
        fv = float(s)
    except ValueError as exc:
        raise ContractError(f"Row {row_idx}: treatment must be 0 or 1, got {raw!r}") from exc
    if not math.isfinite(fv) or fv not in (0.0, 1.0):
        raise ContractError(f"Row {row_idx}: treatment must be exact 0 or 1, got {raw!r}")
    return int(fv)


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
    try:
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ContractError(f"CSV file has no header: {path}")
            for col in (treatment_col, outcome_col):
                if col not in reader.fieldnames:
                    raise ContractError(
                        f"Column {col!r} not found in CSV header {reader.fieldnames}"
                    )
            if strata_col is not None and strata_col not in reader.fieldnames:
                raise ContractError(f"Strata column {strata_col!r} not found in CSV header")
            for row_idx, row in enumerate(reader, start=2):
                raw_t = row.get(treatment_col)
                raw_y = row.get(outcome_col)
                if raw_t is None or raw_y is None:
                    raise ContractError(f"Row {row_idx}: missing required column value")
                t_vals.append(_parse_exact_binary_token(raw_t, row_idx))
                try:
                    y_vals.append(float(raw_y))
                except ValueError as exc:
                    raise ContractError(
                        f"Row {row_idx}: invalid numeric outcome {raw_y!r}"
                    ) from exc
                if strata_col is not None:
                    raw_s = row.get(strata_col)
                    if raw_s is None or raw_s.strip() == "":
                        raise ContractError(f"Row {row_idx}: missing strata value")
                    s_vals.append(raw_s)
    except OSError as exc:
        raise ContractError(f"Failed to read CSV file {path}: {exc}") from exc
    return SampleData.from_treatment_outcome(
        t_vals,
        y_vals,
        bounds=bounds,
        strata=s_vals if strata_col is not None else None,
    )


def _read_json_object(path: str, label: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ContractError(f"{label} file not found: {path}")
    try:
        parsed = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"Failed to parse {label} JSON ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise ContractError(f"{label} JSON must be an object")
    return parsed


def _load_moments_json(path: str) -> MomentSummary:
    spec = _read_json_object(path, "Moments")
    bounds_raw = spec.get("bounds")
    if not isinstance(bounds_raw, list) or len(bounds_raw) != 2:
        raise ContractError("Moments JSON must define bounds: [low, high]")
    try:
        bounds = (float(bounds_raw[0]), float(bounds_raw[1]))
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Invalid bounds in moments JSON: {bounds_raw!r}") from exc

    if any(k in spec for k in ("mean0", "std0", "mean1", "std1")):
        missing = [k for k in ("mean0", "std0", "mean1", "std1") if k not in spec]
        if missing:
            raise ContractError(f"Moments JSON missing required fields: {missing}")
        summary = MomentSummary.from_mean_std(
            mean0=spec["mean0"],
            std0=spec["std0"],
            mean1=spec["mean1"],
            std1=spec["std1"],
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
    spec = _read_json_object(path, "Table")
    n_x = spec.get("n_x", 2)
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
            print(_dump_json(res.to_dict()))
            return 0

        if args.command == "curve":
            data = _load_input(args)
            try:
                gammas = [float(x.strip()) for x in args.gammas.split(",") if x.strip()]
            except ValueError as exc:
                raise ContractError(f"Invalid --gammas list: {args.gammas!r}") from exc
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
            print(_dump_json(res_c.to_dict()))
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
            print(_dump_json(res_g.to_dict()))
            return 0

        if args.command == "certify":
            summary = _load_moments_json(args.moments_json)
            cert = certify_bound(summary, args.gamma, sense=args.sense, deg_lam=args.deg_lam)
            out_path = Path(args.out)
            try:
                out_path.write_text(_dump_json(cert), encoding="utf-8")
            except OSError as exc:
                raise ContractError(f"Failed to write certificate to {out_path}: {exc}") from exc
            print(
                _dump_json(
                    {
                        "ok": True,
                        "out": str(out_path),
                        "sense": cert["sense"],
                        "certified_ate_bound_rat": cert["certified_ate_bound_rat"],
                        "certified_ate_bound_float": cert["certified_ate_bound_float"],
                        "gen_sec": cert["gen_sec"],
                    }
                )
            )
            return 0

        if args.command == "verify-cert":
            ver = verify_certificate_file(args.cert_path)
            print(_dump_json(ver))
            return 0

        if args.command in ("graph-bounds", "falsify-graph"):
            table = _load_table_json(args.table_json)
            tol = args.sample_tol
            if args.hoeffding_alpha is not None:
                tol = max(tol, table.hoeffding_radius(args.hoeffding_alpha))
            if args.command == "graph-bounds":
                res_gb = solve_ctm_bounds(table, query=args.query, sample_tol=tol)
                print(_dump_json(res_gb.to_dict()))
                return 0
            res_fg = falsify_graph(table, graph=args.graph, sample_tol=tol)
            print(_dump_json(res_fg.to_dict()))
            return 0

        raise ContractError(f"Unknown command: {args.command}")
    except ContractError as exc:
        print(
            _dump_json({"error": type(exc).__name__, "message": str(exc)}),
            file=sys.stderr,
        )
        return 2
    except CausalCertError as exc:
        print(
            _dump_json({"error": type(exc).__name__, "message": str(exc)}),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
