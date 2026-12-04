# Acceptance tests

## The question

A local validation asks whether a performance measure is *above* a minimum
acceptable value \(\tau\), fixed before the study. The hypotheses are

\[
H_0: p \le \tau \qquad \text{against} \qquad H_1: p > \tau .
\]

Sensitivity, specificity, predictive values and accuracy are all binomial
proportions given the number of trials: sensitivity is the number of true
positives among the reference-standard positives, and so on.
`ConfusionCounts.counts(metric)` returns the pair.

## Exact test and bound

With \(x\) successes in \(n\) trials, the exact p-value is
\(P(X \ge x \mid p = \tau)\) for \(X \sim \text{Binomial}(n, \tau)\). The
one-sided Clopper-Pearson lower bound \(L\) is the smallest \(p\) with
\(P(X \ge x \mid p) \ge \alpha\). The test rejects \(H_0\) exactly when
\(L > \tau\), so the bound and the test always agree.

```python
bs.acceptance_test(179, 190, 0.9).status  # 'pass'
bs.acceptance_test(178, 190, 0.9).status  # 'fail'
```

The exact test controls the type I error at every \(n\). The test suite
computes the probability of passing when \(p = \tau\) exactly, by summing the
binomial probabilities, and checks that it never exceeds \(\alpha\).

## Why not the normal approximation

The Wald test, which compares the estimate minus 1.645 standard errors with
the target, is still common. At the sample sizes of local studies it accepts
far too often. Probability of accepting when the true value equals the
target (nominal 5 %), from `benchmarks/bench_thresholds.py`:

| Trials | Target | Exact test | Wald test |
| --- | --- | --- | --- |
| 60 | 0.85 | 0.042 | 0.097 |
| 60 | 0.95 | 0.046 | 0.192 |
| 100 | 0.95 | 0.037 | 0.118 |
| 200 | 0.95 | 0.026 | 0.124 |

## Insufficient studies

With \(n\) trials and no failures the p-value is \(\tau^n\). If
\(\tau^n > \alpha\), the study cannot pass whatever happens, and bedside
reports the status `"insufficient"` rather than `"fail"`. The minimum is

\[
n_{\min} = \left\lceil \frac{\log \alpha}{\log \tau} \right\rceil ,
\]

the exact form of the "rule of three":

```python
bs.minimum_trials(0.95), bs.minimum_trials(0.9), bs.minimum_trials(0.8)
# (59, 29, 14)
```

## Several requirements

`validate` and `validate_counts` test each requirement and accept only if
all pass. A wrong acceptance requires every individual test to be wrong, so
the overall decision has level \(\alpha\) without adjustment (an
intersection-union test, Berger 1982). Adjusting for multiplicity here would
only cost power.

## Predictive values

PPV and NPV depend on the prevalence of the sample. A study that enrols
consecutive patients estimates them for that population; with a
case-control design they are not meaningful. bedside reports them with exact
intervals but they should be interpreted with the sampling design in mind.
