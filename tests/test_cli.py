from __future__ import annotations

import json

import numpy as np
import pytest

from bedside import __version__
from bedside.cli import main
from bedside.datasets import simulate_cohort


@pytest.fixture
def csv_files(tmp_path):
    cohort = simulate_cohort(4000, prevalence=0.3, seed=21)
    rows = ["label,score,band"] + [
        f"{y},{s:.6f},{'old' if a >= 65 else 'young'}"
        for y, s, a in zip(cohort.y_true, cohort.scores, cohort.age, strict=True)
    ]
    data = tmp_path / "data.csv"
    data.write_text("\n".join(rows) + "\n")
    empty = tmp_path / "empty.csv"
    empty.write_text("label,score\n")
    bad = tmp_path / "bad.csv"
    bad.write_text("label,score\n1,abc\n")
    tiny = tmp_path / "tiny.csv"
    tiny.write_text("label,score,band\n1,0.9,a\n0,0.1,a\n1,0.8,b\n")
    return {"data": str(data), "empty": str(empty), "bad": str(bad), "tiny": str(tiny)}


def test_sample_size_and_plan(capsys):
    assert main(["sample-size", "--expected", "0.95", "--target", "0.85"]) == 0
    assert "n = 68" in capsys.readouterr().out
    assert (
        main(
            [
                "plan",
                "--sensitivity",
                "0.95",
                "0.85",
                "--specificity",
                "0.9",
                "0.8",
                "--prevalence",
                "0.2",
            ]
        )
        == 0
    )
    assert "enrol 479" in capsys.readouterr().out
    assert main(["plan", "--prevalence", "0.2"]) == 2


def test_accept(capsys):
    assert main(["accept", "--successes", "179", "--trials", "190", "--target", "0.9"]) == 0
    assert "PASS" in capsys.readouterr().out
    assert main(["accept", "--successes", "178", "--trials", "190", "--target", "0.9"]) == 1
    assert (
        main(
            [
                "--alpha",
                "0.01",
                "accept",
                "--successes",
                "179",
                "--trials",
                "190",
                "--target",
                "0.9",
            ]
        )
        == 1
    )


def test_threshold(csv_files, capsys):
    assert main(["threshold", csv_files["data"], "--sensitivity", "0.85"]) == 0
    assert "guaranteed sensitivity" in capsys.readouterr().out
    assert main(["threshold", csv_files["data"], "--sensitivity", "0.85", "--group", "band"]) == 0
    assert "common threshold" in capsys.readouterr().out
    assert main(["threshold", csv_files["tiny"], "--sensitivity", "0.9", "--group", "band"]) == 1


def test_validate(csv_files, capsys, tmp_path):
    report = tmp_path / "report.md"
    status = main(
        [
            "validate",
            csv_files["data"],
            "--threshold",
            "0.5",
            "--sensitivity",
            "0.8",
            "--report",
            str(report),
        ]
    )
    out = capsys.readouterr().out
    assert status in (0, 1)
    assert "report written" in out
    assert report.read_text().startswith("# Local validation report")
    js = tmp_path / "report.json"
    main(
        [
            "validate",
            csv_files["data"],
            "--threshold",
            "0.5",
            "--sensitivity",
            "0.8",
            "--group",
            "band",
            "--report",
            str(js),
            "--guideline",
            "tripod+ai",
        ]
    )
    assert json.loads(js.read_text())["guideline"] == "tripod+ai"
    assert main(["validate", csv_files["data"], "--threshold", "0.5"]) == 2


def test_csv_errors(csv_files, capsys):
    assert main(["threshold", csv_files["empty"], "--sensitivity", "0.9"]) == 2
    assert "no data rows" in capsys.readouterr().err
    assert main(["threshold", csv_files["bad"], "--sensitivity", "0.9"]) == 2
    assert main(["threshold", csv_files["data"], "--sensitivity", "0.9", "--group", "nope"]) == 2
    assert "missing column" in capsys.readouterr().err
    assert main(["threshold", "/nonexistent.csv", "--sensitivity", "0.9"]) == 2


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_numpy_is_used():
    assert np.__version__
