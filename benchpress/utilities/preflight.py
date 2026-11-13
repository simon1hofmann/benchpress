"""Whole-test subprocess preflight, outside measured compilation time."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest


def timeout_preflight(benchmark, request, *_args, **_kwargs):
    command = [
        sys.executable,
        "-m",
        "pytest",
        str(request.config.rootpath / request.node.nodeid),
        "-o",
        "addopts=",
        "--benchmark-disable",
        "--timeout-skip-list=0",
        "-q",
    ]
    if request.config.inipath:
        command.extend(["-c", str(request.config.inipath)])
    environment = os.environ.copy()
    environment.pop("PYTEST_ADDOPTS", None)
    started = perf_counter()
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment,
        start_new_session=os.name != "nt",
    ) as process:
        try:
            output, _ = process.communicate(timeout=benchmark.timeout_skip_list)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            skipfile = Path(benchmark.skipfile)
            entries = skipfile.read_text().splitlines() if skipfile.exists() else []
            if benchmark.fullname not in entries:
                with skipfile.open("a") as stream:
                    stream.write(benchmark.fullname + "\n")
            pytest.fail(
                f"Test exceeded {benchmark.timeout_skip_list}s; added to {skipfile}",
                pytrace=False,
            )
        if process.returncode:
            pytest.fail(f"Timeout preflight failed:\n{output}", pytrace=False)
    benchmark.extra_info["preflight_seconds"] = perf_counter() - started
