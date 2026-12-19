#!/usr/bin/env python3
"""
Read an Optuna-style trials CSV and print models that meet a minimum accuracy
while minimizing avg_resource, clock_cycles, and bops (separately among feasible
rows), plus the Pareto set where no trial is strictly better on all three at once.

Default accuracy floor is 0.62 (val_acc in 0–1 scale); override with --min-acc.

By default, trials are dropped unless activations have exactly one sigmoid on the
final layer only (no other sigmoids). Pass --any-sigmoid to disable that filter.

By default, the units list must include at least one layer width of 16. Pass
--skip-hidden-16 to disable that filter.
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
import sys
from pathlib import Path


def _float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key, "").strip()
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _is_complete(row: dict[str, str]) -> bool:
    state = row.get("state", "").strip()
    return "COMPLETE" in state


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def filter_feasible(
    rows: list[dict[str, str]],
    acc_col: str,
    min_acc: float,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in rows:
        if not _is_complete(row):
            continue
        acc = _float(row, acc_col)
        res = _float(row, "avg_resource")
        cyc = _float(row, "clock_cycles")
        bops = _float(row, "bops")
        if acc is None or res is None or cyc is None or bops is None:
            continue
        if acc < min_acc:
            continue
        out.append(row)
    return out


def _parse_acts(row: dict[str, str]) -> list[str] | None:
    raw = row.get("acts", "").strip()
    if not raw:
        return None
    try:
        v = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(v, list):
        return None
    return [str(x).strip().lower() for x in v]


def _sigmoid_exactly_one_at_end_only(row: dict[str, str]) -> bool:
    """True if there is exactly one sigmoid and it is the last activation."""
    acts = _parse_acts(row)
    if not acts:
        return False
    sig_i = [i for i, a in enumerate(acts) if a == "sigmoid"]
    return len(sig_i) == 1 and sig_i[0] == len(acts) - 1


def _units_have_layer_16(row: dict[str, str]) -> bool:
    """True if parsed units contains a width equal to 16 (float-tolerant)."""
    raw = row.get("units", "").strip()
    if not raw:
        return False
    try:
        v = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return False
    if not isinstance(v, list):
        return False
    for x in v:
        try:
            w = float(x)
        except (TypeError, ValueError):
            continue
        if math.isclose(w, 16.0, rel_tol=0.0, abs_tol=1e-6):
            return True
    return False


def _metrics_triple(r: dict[str, str]) -> tuple[float, float, float] | None:
    res = _float(r, "avg_resource")
    cyc = _float(r, "clock_cycles")
    bops = _float(r, "bops")
    if res is None or cyc is None or bops is None:
        return None
    return (res, cyc, bops)


def _dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    """True if a is <= b on all objectives (minimize) and strictly < on at least one."""
    return a[0] <= b[0] and a[1] <= b[1] and a[2] <= b[2] and (a[0] < b[0] or a[1] < b[1] or a[2] < b[2])


def pareto_optimal_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    indexed: list[tuple[dict[str, str], tuple[float, float, float]]] = []
    for r in rows:
        t = _metrics_triple(r)
        if t is not None:
            indexed.append((r, t))
    pareto: list[dict[str, str]] = []
    for r, tr in indexed:
        dominated = any(_dominates(other_tr, tr) for other, other_tr in indexed if other is not r)
        if not dominated:
            pareto.append(r)
    pareto.sort(key=lambda row: _metrics_triple(row) or (0.0, 0.0, 0.0))
    return pareto


def min_metric_rows(rows: list[dict[str, str]], key: str) -> tuple[float, list[dict[str, str]]]:
    vals = [_float(r, key) for r in rows]
    vals = [v for v in vals if v is not None]
    if not vals:
        return float("nan"), []
    m = min(vals)
    winners = []
    for r in rows:
        v = _float(r, key)
        if v is not None and math.isclose(v, m, rel_tol=0.0, abs_tol=1e-9):
            winners.append(r)
    return m, winners


def summarize_row(r: dict[str, str]) -> str:
    trial = r.get("trial", "")
    units = r.get("units", "")
    acts = r.get("acts", "")
    nl = r.get("num_layers", "")
    va = r.get("val_acc", "")
    ta = r.get("test_acc", "")
    ar = r.get("avg_resource", "")
    cc = r.get("clock_cycles", "")
    bp = r.get("bops", "")
    return (
        f"trial={trial!r}  num_layers={nl}  val_acc={va}  test_acc={ta}  "
        f"avg_resource={ar}  clock_cycles={cc}  bops={bp}\n  units={units}\n  acts={acts}"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results"
        / "results_8-28_clean_500trial_5epoch_20pop_snac-pack"
        / "trials.csv",
        help="Path to trials.csv",
    )
    p.add_argument(
        "--min-acc",
        type=float,
        default=0.62,
        help="Minimum accuracy in 0–1 scale, inclusive (default: 0.62)",
    )
    p.add_argument(
        "--acc-column",
        choices=("val_acc", "test_acc"),
        default="val_acc",
        help="Which accuracy column to threshold (default: val_acc)",
    )
    p.add_argument(
        "--any-sigmoid",
        action="store_true",
        help="Do not require exactly one sigmoid on the final layer only",
    )
    p.add_argument(
        "--skip-hidden-16",
        action="store_true",
        help="Do not require at least one hidden layer width of 16 in units",
    )
    args = p.parse_args()

    if not args.csv_path.is_file():
        print(f"File not found: {args.csv_path}", file=sys.stderr)
        return 1

    rows = load_rows(args.csv_path)
    feasible = filter_feasible(rows, args.acc_column, args.min_acc)

    extra_notes: list[str] = []
    if not args.any_sigmoid:
        before = len(feasible)
        feasible = [r for r in feasible if _sigmoid_exactly_one_at_end_only(r)]
        extra_notes.append(
            f"sigmoid: exactly one at final layer only ({before} -> {len(feasible)})"
        )
    if not args.skip_hidden_16:
        before = len(feasible)
        feasible = [r for r in feasible if _units_have_layer_16(r)]
        extra_notes.append(f"units includes width 16 ({before} -> {len(feasible)})")

    suffix = ""
    if extra_notes:
        suffix = ", " + ", ".join(extra_notes)

    print(f"CSV: {args.csv_path}")
    print(
        f"Feasible rows ({args.acc_column} >= {args.min_acc}, COMPLETE, "
        f"numeric {args.acc_column}/avg_resource/clock_cycles/bops{suffix}): "
        f"{len(feasible)}"
    )
    if not feasible:
        print("No rows match the criteria.")
        return 0

    min_res, res_winners = min_metric_rows(feasible, "avg_resource")
    min_cyc, cyc_winners = min_metric_rows(feasible, "clock_cycles")
    min_bops, bops_winners = min_metric_rows(feasible, "bops")

    print()
    print(f"Lowest avg_resource among feasible: {min_res:g}")
    for r in res_winners:
        print(summarize_row(r))
        print()

    print(f"Lowest clock_cycles among feasible: {min_cyc:g}")
    for r in cyc_winners:
        print(summarize_row(r))
        print()

    print(f"Lowest bops among feasible: {min_bops:g}")
    for r in bops_winners:
        print(summarize_row(r))
        print()

    pareto = pareto_optimal_rows(feasible)
    print(
        "Pareto-optimal among feasible (no other feasible trial has "
        "lower or equal avg_resource, clock_cycles, AND bops with at least one strictly lower):"
    )
    for r in pareto:
        print(summarize_row(r))
        print()

    # Rows that hit single-objective minima (if any overlap)
    both = [r for r in res_winners if r in cyc_winners]
    if both:
        print("Trials tied for BOTH lowest avg_resource and lowest clock_cycles among feasible:")
        for r in both:
            print(summarize_row(r))
            print()

    triple = [r for r in res_winners if r in cyc_winners and r in bops_winners]
    if triple:
        print("Trials tied for lowest avg_resource, lowest clock_cycles, AND lowest bops among feasible:")
        for r in triple:
            print(summarize_row(r))
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
