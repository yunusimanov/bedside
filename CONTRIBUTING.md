# Contributing to bedside

Thank you for considering a contribution. Bug reports, documentation fixes,
new acceptance criteria, planning tools, reporting templates and simulation
studies are all welcome.

## Ground rules

- Be respectful. All participation is covered by the
  [Code of Conduct](CODE_OF_CONDUCT.md).
- Every statistical method needs a stated guarantee, a reference and a
  simulation test that checks the guarantee.
- Public functions and classes need NumPy style docstrings and type hints.

## Development setup

```bash
git clone https://github.com/yunusimanov/bedside.git
cd bedside
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

## Running the checks

```bash
pytest                       # unit tests, doctests and simulation checks
pytest -m "not slow"         # skip the longer simulations
ruff check .                 # lint
ruff format .                # format
mypy                         # static types (strict mode)
mkdocs serve                 # documentation preview
nox                          # everything, on all supported Python versions
```

## Pull requests

1. Open an issue first for larger changes so the design can be discussed.
2. Create a branch from `main`.
3. Add tests. Coverage should not decrease.
4. Add an entry under `Unreleased` in [CHANGELOG.md](CHANGELOG.md).
5. Make sure all checks pass, then open the pull request.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/),
for example `feat(planning): add a two-stage design` or
`fix(thresholds): handle a class without cases`.

## Reporting bugs

Use the bug report template and include a minimal reproducible example, the
bedside version (`python -c "import bedside; print(bedside.__version__)"`)
and your Python and NumPy versions.

## Security issues

Do not open public issues for security problems. See [SECURITY.md](SECURITY.md).

## License

By contributing you agree that your contributions are licensed under the
[Mozilla Public License 2.0](LICENSE).
