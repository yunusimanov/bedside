"""Coverage of guaranteed versus naive thresholds, and of acceptance tests.

Run with ``python benchmarks/bench_thresholds.py``. For binormal scores the
true sensitivity and specificity at any threshold are known, so the share of
repetitions in which a threshold meets its target can be measured exactly.

The guaranteed threshold should meet the target in at least 95 % of the
repetitions; the naive threshold, chosen to match the target on the
calibration data, typically in about half.

The second table checks the type I error of the exact acceptance test when
the true sensitivity equals the target, against the Wald test that uses
the normal approximation.
"""

from __future__ import annotations

import argparse
import math
from statistics import NormalDist

import numpy as np

from bedside import acceptance_test, calibrate_threshold
from bedside.datasets import simulate_scores, true_rates


def threshold_table(reps: int) -> None:
    settings = [
        (300, 0.2, 0.85, 0.90),
        (1000, 0.2, 0.85, 0.90),
        (1000, 0.1, 0.90, 0.95),
        (5000, 0.05, 0.90, 0.95),
    ]
    print(f"{'n':>6s} {'prev':>5s} {'auc':>5s} {'target':>7s} {'guaranteed':>11s} {'naive':>7s}")
    for n, prevalence, auc, target in settings:
        guaranteed = naive = 0
        for seed in range(reps):
            y, s = simulate_scores(n, prevalence=prevalence, auc=auc, seed=seed)
            cal = calibrate_threshold(y, s, sensitivity=target)
            guaranteed += true_rates(cal.threshold, auc)[0] >= target
            assert cal.naive_threshold is not None
            naive += true_rates(cal.naive_threshold, auc)[0] >= target
        print(
            f"{n:6d} {prevalence:5.2f} {auc:5.2f} {target:7.2f} "
            f"{guaranteed / reps:11.3f} {naive / reps:7.3f}"
        )


def type_one_error_table() -> None:
    z = NormalDist().inv_cdf(0.95)
    print(f"\n{'n':>5s} {'target':>7s} {'exact test':>11s} {'Wald test':>10s}")
    for n in (30, 60, 100, 200):
        for target in (0.85, 0.95):
            pmf = np.array(
                [math.comb(n, x) * target**x * (1 - target) ** (n - x) for x in range(n + 1)]
            )
            exact = sum(pmf[x] for x in range(n + 1) if acceptance_test(x, n, target).passed)
            wald = 0.0
            for x in range(n + 1):
                p = x / n
                se = math.sqrt(max(p * (1 - p), 1e-12) / n)
                if p - z * se > target:
                    wald += pmf[x]
            print(f"{n:5d} {target:7.2f} {exact:11.4f} {wald:10.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=1000, help="repetitions per setting")
    args = parser.parse_args()
    threshold_table(args.reps)
    type_one_error_table()


if __name__ == "__main__":
    main()
