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
# Modified in 2026 for the MQT Core integration.
"""Test summit benchmarks"""

import pytest
from mqt.core.mlir import OutputFormat
from qiskit.circuit.library import QuantumVolume, efficient_su2

from benchpress.config import Configuration
from benchpress.mqt_cc_gym.utils.io import mqt_prepare_compile
from benchpress.qiskit_gym.circuits import bv_all_ones, trivial_bvlike_circuit
from benchpress.utilities.io import (
    input_circuit_properties,
    output_circuit_properties,
    qasm_circuit_loader,
)
from benchpress.utilities.validation import circuit_validator
from benchpress.workouts.device_transpile import WorkoutDeviceTranspile100Q
from benchpress.workouts.validation import benchpress_test_validation

BACKEND = Configuration.backend()
TWO_Q_GATE = BACKEND.two_q_gate_type


def _skip_if_too_large(benchmark):
    if benchmark.extra_info["input_num_qubits"] > BACKEND.num_qubits:
        pytest.skip("Circuit too large for given backend.")


def _prepare(prog):
    return mqt_prepare_compile(prog, BACKEND)


@benchpress_test_validation
class TestWorkoutDeviceTranspile100Q(WorkoutDeviceTranspile100Q):
    def test_QFT_100_transpile(self, benchmark):
        prog = qasm_circuit_loader(
            Configuration.get_qasm_dir("qft") + "qft_N100.qasm", benchmark
        )
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_QV_100_transpile(self, benchmark):
        prog = QuantumVolume(100, 100, seed=12345)
        input_circuit_properties(prog, benchmark)
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_circSU2_89_transpile(self, benchmark):
        prog = efficient_su2(89, reps=3, entanglement="circular")
        input_circuit_properties(prog, benchmark)
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)
        assert set(result.parameters) == set(prog.parameters)
        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_circSU2_100_transpile(self, benchmark):
        prog = efficient_su2(100, reps=3, entanglement="circular")
        input_circuit_properties(prog, benchmark)
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)
        assert set(result.parameters) == set(prog.parameters)
        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_BV_100_transpile(self, benchmark):
        prog = bv_all_ones(100)
        input_circuit_properties(prog, benchmark)
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_square_heisenberg_100_transpile(self, benchmark):
        prog = qasm_circuit_loader(
            Configuration.get_qasm_dir("square-heisenberg")
            + "square_heisenberg_N100.qasm",
            benchmark,
        )
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_QAOA_100_transpile(self, benchmark):
        prog = qasm_circuit_loader(
            Configuration.get_qasm_dir("qaoa") + "qaoa_barabasi_albert_N100_3reps.qasm",
            benchmark,
        )
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_BVlike_simplification_transpile(self, benchmark):
        prog = trivial_bvlike_circuit(100)
        input_circuit_properties(prog, benchmark)
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)

    def test_clifford_100_transpile(self, benchmark):
        prog = qasm_circuit_loader(
            Configuration.get_qasm_dir("clifford") + "clifford_100_12345.qasm",
            benchmark,
        )
        _skip_if_too_large(benchmark)
        setup = _prepare(prog)

        @benchmark
        def result():
            return setup.compile(output=OutputFormat.QC)

        result = result.to_qiskit(target=setup.target)

        output_circuit_properties(result, TWO_Q_GATE, benchmark)
        assert circuit_validator(result, BACKEND)
