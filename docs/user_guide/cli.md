# Command line

```bash
bedside --help
```

| Command | Purpose |
| --- | --- |
| `bedside sample-size --expected 0.95 --target 0.85` | Trials for one requirement |
| `bedside plan --sensitivity 0.95 0.85 --specificity 0.9 0.8 --prevalence 0.2` | Full study plan with enrolment |
| `bedside accept --successes 179 --trials 190 --target 0.9` | Exact acceptance test from counts |
| `bedside threshold calibration.csv --sensitivity 0.9 [--group band]` | Guaranteed threshold |
| `bedside validate validation.csv --threshold 0.7 --sensitivity 0.8 --report report.md` | Validation and report |

The global option `--alpha` sets the one-sided level (default 0.05) and goes
before the command: `bedside --alpha 0.025 accept ...`.

CSV files need a header row. The default columns are `label` (0 or 1) and
`score`; change them with `--label-column` and `--score-column`, and add
`--group COLUMN` for subgroup analyses.

The exit status is 0 on success or acceptance, 1 when a requirement is not
demonstrated or no common threshold exists, and 2 for invalid input, so the
commands can gate an automated deployment pipeline.
