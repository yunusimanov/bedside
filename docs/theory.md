# Theory

## Exact binomial inference

For \(X \sim \text{Binomial}(n, p)\) and an observed count \(x\):

- the one-sided p-value for \(H_0: p \le \tau\) is
  \(P(X \ge x \mid \tau) = \sum_{k \ge x} \binom{n}{k} \tau^k (1-\tau)^{n-k}\);
- the one-sided \(1 - \alpha\) Clopper-Pearson lower bound \(L\) solves
  \(P(X \ge x \mid L) = \alpha\), equivalently \(L\) is the \(\alpha\)
  quantile of \(\text{Beta}(x, n - x + 1)\);
- the two-sided \(1 - \alpha\) interval uses \(\alpha/2\) on each side
  (Clopper and Pearson, 1934).

bedside computes the full probability mass function in log space with
NumPy, which is exact up to rounding for any \(n\), and inverts the tail
probability by bisection. The test suite compares every quantity with SciPy.

*Guarantee.* \(P_\tau(\text{reject}) \le \alpha\) for every \(n\), and
\(P_p(L \le p) \ge 1 - \alpha\) for every \(p\).

## Intersection-union tests

Let \(H_0 = \bigcup_j H_{0j}\), the union of the null hypotheses "requirement
\(j\) fails". Rejecting \(H_0\) when every \(H_{0j}\) is rejected at level
\(\alpha\) gives a level-\(\alpha\) test of \(H_0\) (Berger, 1982), because
under \(H_0\) at least one \(H_{0j}\) is true and it is rejected with
probability at most \(\alpha\). Accepting a system only when all of its
requirements, and all of its subgroups, pass is therefore valid without
multiplicity adjustment.

Per-subgroup claims ("the system works in subgroup \(g\)") are a union of
statements and need familywise error control. bedside uses Holm's step-down
procedure (Holm, 1979) by default.

## Power and sample size

With critical count \(c(n) = \min\{c : P(X \ge c \mid \tau) \le \alpha\}\),
the exact power at the true value \(p_1\) is
\(\pi(n) = P(X \ge c(n) \mid p_1)\). Because \(c(n)\) is an integer, \(\pi(n)\)
is a sawtooth function of \(n\) (Chernick and Liu, 2002). bedside reports the
smallest \(n\) with \(\pi(n) \ge 1 - \beta\) and the robust size
\(\min\{n : \pi(m) \ge 1 - \beta \ \forall m \in [n, N]\}\), with the horizon
\(N\) at least twice the normal approximation.

With consecutive enrolment of \(N\) patients and prevalence \(\pi_0\), the
number of positives is \(\text{Binomial}(N, \pi_0)\) and the number of
negatives is \(N\) minus it. `plan_study` finds the smallest \(N\) with
\(P(n_+ \le X \le N - n_-) \ge\) assurance.

## Threshold guarantees

Let \(S_1, \dots, S_n\) be i.i.d. scores of positive cases with distribution
function \(F\), and \(S_{(k)}\) the \(k\)-th smallest. A case is predicted
positive when its score is at least \(t\), so the true sensitivity is
\(1 - F(t^-)\).

**Lemma.** For any \(F\), \(F(S_{(k)}^-)\) is stochastically smaller than the
\(k\)-th order statistic \(U_{(k)}\) of \(n\) uniforms, and
\(P(U_{(k)} > u) = P(\text{Binomial}(n, u) \le k - 1)\).

Hence, with \(t = S_{(k)}\),

\[
P\big(1 - F(t^-) < \tau\big) \le P\big(\text{Binomial}(n, 1 - \tau) \le k - 1\big),
\]

and bedside uses the largest \(k\) for which the right side is at most
\(\alpha\). Such a \(k \ge 1\) exists exactly when \(\tau^n \le \alpha\), the
same minimum as for the acceptance test. This is the Neyman-Pearson
umbrella construction of Tong, Feng and Li (2018) and a special case of
distribution-free tolerance limits (Wilks, 1941).

For specificity, with negative scores \(V_{(1)} \le \dots \le V_{(m)}\) and
the threshold just above \(V_{(j)}\), the true specificity is \(G(V_{(j)})\),
which is stochastically larger than \(U_{(j)}\), so

\[
P\big(G(V_{(j)}) < \tau\big) \le P\big(\text{Binomial}(m, \tau) \ge j\big),
\]

and bedside takes the smallest admissible \(j\).

**Several guarantees.** Sensitivity is non-increasing and specificity
non-decreasing in \(t\). Any threshold below every sensitivity limit and
above every specificity limit inherits all guarantees, which hold together
with probability at least \(1 - \sum \alpha_i\) by the union bound. This gives
the joint sensitivity and specificity guarantee (\(\alpha/2\) each) and the
common subgroup threshold (\(\alpha/G\) per subgroup).

## Simulation checks

The test suite repeats the calibration on independent binormal samples with
known true sensitivity and specificity, including heavily tied discrete
scores, and checks that the guarantees hold at the nominal rate. The
benchmark script `benchmarks/bench_thresholds.py` reports the same
comparison at larger scale.
