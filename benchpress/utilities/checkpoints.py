"""Opt-in serial checkpoint/resume support: -p benchpress.utilities.checkpoints."""

import hashlib
import json
import os
import platform
import threading
import time
from importlib.metadata import distributions
from pathlib import Path

import pytest

from benchpress.config import Configuration


def read_checkpoint(path):
    """Return the context and completed cases; tolerate a torn final write."""
    lines = Path(path).read_text().splitlines()
    records = []
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    if not records or "context" not in records[0]:
        raise ValueError("Checkpoint has no context header")
    cases, pending = {}, {}
    for record in records[1:]:
        node = record["nodeid"]
        if record["when"] == "setup":
            pending[node] = []
        pending.setdefault(node, []).append(record)
        if record["when"] == "teardown":
            cases[node] = pending.pop(node)
    return records[0]["context"], cases


def context(config, items):
    """Reject resuming under changed sources, dependencies or measurement settings."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(set(root.rglob("*.py")) | {Path(item.path) for item in items}):
        digest.update(
            str(path.relative_to(root) if path.is_relative_to(root) else path).encode()
        )
        digest.update(path.read_bytes())
    # Output paths and display options do not change measurement semantics.
    options = {
        key: value
        for key, value in vars(config.option).items()
        if key.startswith("benchmark_")
        and key
        not in {
            "benchmark_json",
            "benchmark_save",
            "benchmark_autosave",
            "benchmark_storage",
            "benchmark_compare",
            "benchmark_compare_fail",
            "benchmark_columns",
            "benchmark_sort",
            "benchmark_group_by",
            "benchmark_histogram",
            "benchmark_verbose",
            "benchmark_quiet",
        }
    }
    core_build = None
    if any("mqt_cc_gym" in item.path.parts for item in items):
        from benchpress.mqt_cc_gym.conftest import _core_provenance

        core_build = _core_provenance()
    return {
        "core_build": core_build,
        "format": 1,
        "source_sha256": digest.hexdigest(),
        "configuration": Configuration.options,
        "dependencies": sorted(
            (d.metadata["Name"], d.version) for d in distributions()
        ),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "thread_environment": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "RAYON_NUM_THREADS",
                "QISKIT_NUM_PROCS",
                "QISKIT_PARALLEL",
            )
        },
        "sampling": options,
        "timeout": config.getoption("timeout_skip_list"),
        "cases": [item.nodeid for item in items],
    }


def pytest_addoption(parser):
    group = parser.getgroup("benchpress checkpoints")
    group.addoption("--checkpoint", help="New JSONL checkpoint (never overwritten)")
    group.addoption(
        "--resume-checkpoint",
        help="Resume completed cases from a compatible checkpoint",
    )
    group.addoption(
        "--case-plan", help="JSON array of exact collected node IDs, in execution order"
    )


def pytest_configure(config):
    if config.getoption("resume_checkpoint") and not config.getoption("checkpoint"):
        raise pytest.UsageError("--resume-checkpoint requires a new --checkpoint path")
    if config.getoption("checkpoint"):
        if config.getoption("benchmark_disable") or config.getoption("collectonly"):
            raise pytest.UsageError("Checkpoints require an actual benchmark run")
        if getattr(config.option, "numprocesses", 0):
            raise pytest.UsageError("Checkpoints support serial pytest processes only")
        config.pluginmanager.register(
            Checkpoint(config), "benchpress-checkpoint-writer"
        )


def pytest_collection_modifyitems(config, items):
    path = config.getoption("case_plan")
    if not path:
        return
    try:
        plan = json.loads(Path(path).read_text())
        if (
            not isinstance(plan, list)
            or not plan
            or not all(isinstance(n, str) for n in plan)
        ):
            raise ValueError("Expected a nonempty JSON array of node IDs")
        if len(plan) != len(set(plan)):
            raise ValueError("Duplicate case IDs")
        by_id = {item.nodeid: item for item in items}
        if set(plan) - by_id.keys():
            raise ValueError(f"Cases not collected: {sorted(set(plan) - by_id.keys())}")
    except (OSError, ValueError) as error:
        raise pytest.UsageError(str(error)) from error
    selected = set(plan)
    config.hook.pytest_deselected(
        items=[item for item in items if item.nodeid not in selected]
    )
    items[:] = [by_id[node] for node in plan]


class Checkpoint:
    def __init__(self, config):
        self.config = config
        self.stream = None
        self.stop = threading.Event()
        self.thread = None
        self.completed = 0
        self.started = time.monotonic()

    def write(self, record):
        self.stream.write(json.dumps(record, default=str) + "\n")
        self.stream.flush()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        current = json.loads(
            json.dumps(context(self.config, session.items), default=str)
        )
        previous = {}
        try:
            if path := self.config.getoption("resume_checkpoint"):
                old, previous = read_checkpoint(path)
                if old != current:
                    raise ValueError(
                        "Checkpoint context differs; start a new evaluation"
                    )
            self.stream = Path(self.config.getoption("checkpoint")).open("x")  # noqa: SIM115 - closed in pytest_sessionfinish
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise pytest.UsageError(str(error)) from error
        self.write({"context": current})
        for records in previous.values():
            for record in records:
                self.write(record)
        skipped = [item for item in session.items if item.nodeid in previous]
        self.config.hook.pytest_deselected(items=skipped)
        session.items[:] = [
            item for item in session.items if item.nodeid not in previous
        ]
        session.testscollected = len(session.items)
        self.total = len(session.items)
        self.carried = len(previous)
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.thread.start()

    def heartbeat(self):
        while not self.stop.wait(30):
            self.progress()

    def progress(self):
        done = self.completed
        elapsed = time.monotonic() - self.started
        eta = (
            f"{elapsed / done * (self.total - done) / 60:.1f} min"
            if done
            else "unknown"
        )
        reporter = self.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_line(
                f"[benchpress] {done}/{self.total} completed; {self.total - done} left; "
                f"{self.carried} retained; elapsed {elapsed / 60:.1f} min; rough ETA {eta}"
            )

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        outcome = yield
        report = outcome.get_result()
        record = {
            "nodeid": item.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "duration": report.duration,
        }
        if report.failed or report.skipped:
            record["error"] = str(report.longrepr)
        benchmark = item.funcargs.get("benchmark")
        if report.when == "call" and benchmark is not None and benchmark.stats:
            record["benchmark"] = benchmark.stats.as_dict(include_data=True)
        self.write(record)
        if report.when == "teardown":
            self.completed += 1

    def pytest_sessionfinish(self, session, exitstatus):
        if self.thread and not self.total and self.carried and exitstatus == 5:
            session.exitstatus = 0
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.progress()
        if self.stream:
            self.stream.close()
