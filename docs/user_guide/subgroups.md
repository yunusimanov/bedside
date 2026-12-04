# Subgroups

## Why

Overall accuracy is an average over patients. A model can meet its targets
overall and fail in a subgroup, typically older patients, a minority group
or one site. TRIPOD+AI and STARD-AI both ask for performance in key
subgroups.

## Age bands

```python
bands = bs.age_bands(ages)  # "<18", "18-39", "40-64", "65-79", "80+"
bands = bs.age_bands(ages, edges=(50, 70))  # "<50", "50-69", "70+"
```

## Validation in subgroups

```python
result = bs.validate_subgroups(
    y,
    scores=scores,
    threshold=t,
    groups=bands,
    requirements={"sensitivity": 0.8, "specificity": 0.6},
)
result.accepted_everywhere  # every requirement in every subgroup
result.group_passed  # per subgroup, after Holm adjustment
```

Two different questions are answered:

- **Does the system work in every subgroup?** This is an intersection of
  claims, so it is an intersection-union test and needs no adjustment:
  `accepted_everywhere`.
- **In which subgroups does it work?** These are separate claims. Their
  p-values are adjusted across subgroups (Holm by default, or Bonferroni) so
  that the probability of any false claim stays below \(\alpha\):
  `group_passed` and `adjusted_pvalues`.

Subgroups that are too small to demonstrate a requirement even with a
perfect result are listed in `insufficient_groups`. They are a planning
problem, not evidence of poor performance.

## A threshold for every subgroup

`calibrate_threshold_by_group` computes the sensitivity and specificity
limits in each subgroup at level \(\alpha/G\) and takes the most demanding
ones. The resulting common threshold keeps all guarantees in all subgroups
together with probability at least \(1 - \alpha\).

```python
groups = bs.calibrate_threshold_by_group(y, scores, bands, sensitivity=0.85)
groups.threshold  # None if some subgroup cannot support the guarantee
print(groups.summary())
```
