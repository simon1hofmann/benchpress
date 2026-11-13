# This code is part of Qiskit.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
# Modified in 2026 for shared benchmark sampling.
import pytest
import qiskit
import qiskit_ibm_runtime

from benchpress.utilities.sampling import configure_benchmark


@pytest.fixture
def benchmark(benchmark, request):
    return configure_benchmark(benchmark, request)


def pytest_report_header(config):
    """Add some info about packages and backend to the pytest CLI header"""
    ret = [
        f"qiskit: {qiskit.__version__}",
        f"qiskit_ibm_runtime: {qiskit_ibm_runtime.__version__}",
    ]
    if hasattr(config.known_args_namespace, "timeout_skip_list"):
        ret.append(
            f"timeout_skip_list: {config.known_args_namespace.timeout_skip_list}"
        )
    return ret


def pytest_benchmark_update_json(config, benchmarks, output_json):
    """Adds custom sections to the pytest-benchmark report"""
    output_json["qiskit_info"] = {
        "qiskit": str(qiskit.__version__),
        "qiskit_ibm_runtime": str(qiskit_ibm_runtime.__version__),
    }
