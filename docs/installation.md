# Installation

bedside requires Python 3.10 or newer.

## From PyPI

```bash
pip install bedside
```

The only runtime dependency is NumPy.

## From source

```bash
git clone https://github.com/yunusimanov/bedside.git
cd bedside
pip install -e ".[dev]"
```

| Extra | Contents |
| --- | --- |
| `test` | pytest and pytest-cov |
| `lint` | ruff and mypy |
| `docs` | MkDocs, Material theme and mkdocstrings |
| `dev` | all of the above plus nox and pre-commit |

## Checking the installation

```bash
python -c "import bedside; print(bedside.__version__)"
bedside --version
```
