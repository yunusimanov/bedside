r"""Command line interface.

Examples
--------
Plan a study::

    bedside sample-size --expected 0.95 --target 0.85
    bedside plan --sensitivity 0.95 0.85 --specificity 0.9 0.8 --prevalence 0.2

Test a requirement from counts::

    bedside accept --successes 179 --trials 190 --target 0.9

Calibrate a threshold and validate from CSV files with ``label`` and
``score`` columns (and optionally a group column)::

    bedside threshold calibration.csv --sensitivity 0.9
    bedside validate validation.csv --threshold 0.42 --sensitivity 0.9 \
        --specificity 0.8 --group age_band --report report.md
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bedside._version import __version__
from bedside.exceptions import BedsideError
from bedside.planning.sample_size import plan_study, sample_size
from bedside.reporting.report import StudyInfo, build_report
from bedside.thresholds.calibration import calibrate_threshold, calibrate_threshold_by_group
from bedside.validation.acceptance import acceptance_test
from bedside.validation.local import validate
from bedside.validation.subgroups import validate_subgroups

__all__ = ["main"]


def _read_csv(
    path: str, label: str, score: str, group: str | None
) -> tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.object_] | None]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise BedsideError(f"{path}: no data rows")
    for column in (label, score, group):
        if column is not None and column not in rows[0]:
            raise BedsideError(f"{path}: missing column {column!r}")
    try:
        y = np.array([int(float(r[label])) for r in rows])
        s = np.array([float(r[score]) for r in rows])
    except ValueError as exc:
        raise BedsideError(f"{path}: {exc}") from exc
    g = None if group is None else np.array([r[group] for r in rows], dtype=object)
    return y, s, g


def _requirements(args: argparse.Namespace) -> dict[str, float]:
    reqs = {
        m: getattr(args, m)
        for m in ("sensitivity", "specificity", "ppv", "npv", "accuracy")
        if getattr(args, m, None) is not None
    }
    if not reqs:
        raise BedsideError("give at least one requirement, for example --sensitivity 0.9")
    return reqs


def _cmd_sample_size(args: argparse.Namespace) -> int:
    plan = sample_size(args.expected, args.target, alpha=args.alpha, power=args.power)
    print(plan.summary())
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    reqs = {}
    if args.sensitivity:
        reqs["sensitivity"] = tuple(args.sensitivity)
    if args.specificity:
        reqs["specificity"] = tuple(args.specificity)
    if not reqs:
        raise BedsideError(
            "give --sensitivity EXPECTED TARGET and/or --specificity EXPECTED TARGET"
        )
    plan = plan_study(
        reqs,
        prevalence=args.prevalence,
        alpha=args.alpha,
        power=args.power,
        assurance=args.assurance,
    )
    print(plan.summary())
    return 0


def _cmd_accept(args: argparse.Namespace) -> int:
    test = acceptance_test(args.successes, args.trials, args.target, alpha=args.alpha)
    print(test.summary())
    return 0 if test.passed else 1


def _cmd_threshold(args: argparse.Namespace) -> int:
    y, s, g = _read_csv(args.file, args.label_column, args.score_column, args.group)
    if g is None:
        cal = calibrate_threshold(
            y, s, sensitivity=args.sensitivity, specificity=args.specificity, alpha=args.alpha
        )
        print(cal.summary())
        return 0
    groups = calibrate_threshold_by_group(
        y, s, g, sensitivity=args.sensitivity, specificity=args.specificity, alpha=args.alpha
    )
    print(groups.summary())
    return 0 if groups.threshold is not None else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    y, s, g = _read_csv(args.file, args.label_column, args.score_column, args.group)
    reqs = _requirements(args)
    if g is None:
        result = validate(
            y, scores=s, threshold=args.threshold, requirements=reqs, alpha=args.alpha
        )
        print(result.summary())
        report = build_report(result, study=StudyInfo(title=args.title), guideline=args.guideline)
        accepted = result.accepted
    else:
        sub = validate_subgroups(
            y, scores=s, threshold=args.threshold, groups=g, requirements=reqs, alpha=args.alpha
        )
        print(sub.summary())
        report = build_report(sub, study=StudyInfo(title=args.title), guideline=args.guideline)
        accepted = sub.accepted_everywhere
    if args.report:
        report.save(args.report)
        print(f"report written to {args.report}")
    return 0 if accepted else 1


def _add_requirements(p: argparse.ArgumentParser) -> None:
    for metric in ("sensitivity", "specificity", "ppv", "npv", "accuracy"):
        p.add_argument(f"--{metric}", type=float, default=None, help=f"minimum {metric}")


def _add_csv(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="CSV file with a header row")
    p.add_argument("--label-column", default="label", help="reference standard column (0/1)")
    p.add_argument("--score-column", default="score", help="model score column")
    p.add_argument("--group", default=None, help="optional subgroup column")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bedside",
        description="Exact local validation and threshold selection for clinical AI.",
    )
    parser.add_argument("--version", action="version", version=f"bedside {__version__}")
    parser.add_argument("--alpha", type=float, default=0.05, help="one-sided level (0.05)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample-size", help="trials needed for one requirement")
    p.add_argument("--expected", type=float, required=True)
    p.add_argument("--target", type=float, required=True)
    p.add_argument("--power", type=float, default=0.8)
    p.set_defaults(func=_cmd_sample_size)

    p = sub.add_parser("plan", help="plan a study with consecutive enrolment")
    p.add_argument("--sensitivity", nargs=2, type=float, metavar=("EXPECTED", "TARGET"))
    p.add_argument("--specificity", nargs=2, type=float, metavar=("EXPECTED", "TARGET"))
    p.add_argument("--prevalence", type=float, required=True)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--assurance", type=float, default=0.9)
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("accept", help="exact acceptance test from counts")
    p.add_argument("--successes", type=int, required=True)
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--target", type=float, required=True)
    p.set_defaults(func=_cmd_accept)

    p = sub.add_parser("threshold", help="calibrate a threshold with guarantees")
    _add_csv(p)
    p.add_argument("--sensitivity", type=float, default=None)
    p.add_argument("--specificity", type=float, default=None)
    p.set_defaults(func=_cmd_threshold)

    p = sub.add_parser("validate", help="validate a fixed threshold and write a report")
    _add_csv(p)
    p.add_argument("--threshold", type=float, required=True)
    _add_requirements(p)
    p.add_argument("--report", default=None, help="write a .md or .json report")
    p.add_argument("--title", default="Local validation report")
    p.add_argument("--guideline", choices=["stard-ai", "tripod+ai"], default="stard-ai")
    p.set_defaults(func=_cmd_validate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the exit status.

    The exit status is 0 on success or acceptance, 1 when a requirement is
    not demonstrated or no threshold exists, and 2 for invalid input.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        status: int = args.func(args)
    except (BedsideError, OSError) as exc:
        print(f"bedside: error: {exc}", file=sys.stderr)
        return 2
    return status


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
