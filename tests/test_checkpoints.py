"""Exercise the checkpoint plugin in real pytest processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

from benchpress.utilities.checkpoints import read_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def run_suite(tmp_path, *options):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "benchpress.utilities.checkpoints",
            "--benchmark-min-rounds=1",
            "--benchmark-max-time=0.001",
            "-q",
            *options,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_failure_checkpoint_resume_and_context_guard(tmp_path):
    (tmp_path / "conftest.py").write_text("""import pytest
from benchpress.utilities.sampling import configure_sampling
@pytest.fixture
def benchmark(benchmark):
    return configure_sampling(benchmark)
""")
    (tmp_path / "test_demo.py").write_text("""def test_fails(benchmark, monkeypatch):
    monkeypatch.setattr(benchmark, "_calibrate_timer", lambda runner: (1, 1, None))
    def broken():
        raise ValueError("sample failed")
    benchmark(broken)

def test_passes(benchmark):
    assert benchmark(lambda: 42) == 42
""")
    first = tmp_path / "first.jsonl"
    result = run_suite(
        tmp_path, "--checkpoint", str(first), "--benchmark-json=first.json"
    )
    assert result.returncode == 1, result.stdout + result.stderr
    header, cases = read_checkpoint(first)
    failed = cases["test_demo.py::test_fails"][1]
    assert failed["outcome"] == "failed" and "benchmark" not in failed
    assert cases["test_demo.py::test_passes"][1]["benchmark"]["stats"]["data"]

    # Keep the finished failure but interrupt the successful case before teardown.
    lines = first.read_text().splitlines()
    first.write_text("\n".join(lines[:-1]) + '\n{"nodeid":')
    assert list(read_checkpoint(first)[1]) == ["test_demo.py::test_fails"]
    second = tmp_path / "second.jsonl"
    result = run_suite(
        tmp_path,
        "--checkpoint",
        str(second),
        "--resume-checkpoint",
        str(first),
        "--benchmark-json=second.json",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed, 1 deselected" in result.stdout
    assert read_checkpoint(second)[0] == header
    assert read_checkpoint(second)[1].keys() == cases.keys()
    assert (
        read_checkpoint(second)[1]["test_demo.py::test_fails"]
        == cases["test_demo.py::test_fails"]
    )

    result = run_suite(
        tmp_path,
        "--checkpoint",
        "third.jsonl",
        "--resume-checkpoint",
        str(second),
        "--benchmark-min-rounds=2",
    )
    assert result.returncode == 4 and "context differs" in result.stderr
    assert not (tmp_path / "third.jsonl").exists()
    result = run_suite(
        tmp_path, "--checkpoint=complete.jsonl", "--resume-checkpoint", str(second)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert read_checkpoint(tmp_path / "complete.jsonl")[1] == read_checkpoint(second)[1]

    saved = second.read_bytes()
    result = run_suite(tmp_path, "--checkpoint", str(second))
    assert result.returncode == 4
    assert second.read_bytes() == saved


def test_plan_order_and_teardown_failure(tmp_path):
    (tmp_path / "test_demo.py").write_text("""import pytest
@pytest.fixture
def broken_cleanup():
    yield
    raise RuntimeError("cleanup failed")
def test_a(broken_cleanup):
    pass
def test_b():
    pass
def test_omitted():
    raise AssertionError("must not run")
""")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(["test_demo.py::test_b", "test_demo.py::test_a"]))
    result = run_suite(tmp_path, "--checkpoint=ordered.jsonl", "--case-plan", str(plan))
    assert result.returncode == 1, result.stdout + result.stderr
    _, cases = read_checkpoint(tmp_path / "ordered.jsonl")
    assert list(cases) == ["test_demo.py::test_b", "test_demo.py::test_a"]
    assert cases["test_demo.py::test_a"][-1]["outcome"] == "failed"
    plan.write_text('["test_demo.py::missing"]')
    result = run_suite(tmp_path, "--case-plan", str(plan))
    assert result.returncode == 4 and "not collected" in result.stderr
