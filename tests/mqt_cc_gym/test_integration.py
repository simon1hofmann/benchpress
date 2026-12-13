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
"""Tests for mqt-cc-to-Qiskit conversion used by validation and metrics."""

from types import SimpleNamespace

import pytest
from benchpress.mqt_cc_gym.utils.io import (
    mqt_build_hamiltonian_circuit,
    mqt_create_compiler_target,
    mqt_get_num_qubits,
    mqt_has_control_flow,
    mqt_import_qasm,
    mqt_prepare_compile,
    mqt_record_input_properties,
)
from benchpress.mqt_cc_gym.utils.mqt_backend_utils import (
    get_mqt_bench_backend,
)
from mqt.core.mlir import (
    CompilerTarget,
    OutputFormat,
    PayloadEncoding,
    QCOProgram,
    QCProgram,
)
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate, efficient_su2
from qiskit.quantum_info import Operator, SparsePauliOp
from qiskit.transpiler import CouplingMap, Target

_CX_MEASURED = (
    "OPENQASM 2.0;\n"
    'include "qelib1.inc";\n'
    "qreg q[2];\n"
    "creg c[2];\n"
    "h q[0];\n"
    "cx q[0],q[1];\n"
    "measure q[0] -> c[0];\n"
    "measure q[1] -> c[1];\n"
)


def test_mqt_report_records_adapter_and_runtime_options(monkeypatch):
    import benchpress.mqt_cc_gym.conftest as hooks
    from benchpress.config import Configuration
    from benchpress.mqt_cc_gym.conftest import pytest_benchmark_update_json

    monkeypatch.setitem(
        Configuration.options,
        "mqt-cc",
        {"native_gates": ["sx", "rz", "cz"]},
    )
    monkeypatch.setattr(hooks.os, "cpu_count", lambda: 6)
    monkeypatch.setattr(
        hooks.os, "sched_getaffinity", lambda _pid: {1, 3}, raising=False
    )
    monkeypatch.setattr(
        hooks.core_mlir,
        "CompilationOptions",
        lambda: SimpleNamespace(
            seed=None,
            mapping=SimpleNamespace(
                trials=None, iterations=2, lookahead=17, search_memory_limit=1024
            ),
        ),
    )
    report = {}

    pytest_benchmark_update_json(None, [], report)

    assert "mqt.core" in report["mqt_info"]
    assert len(report["mqt_build"]["mlir_extension_sha256"]) == 64
    assert report["mqt_context"] == {
        "construction_and_binding": "qiskit_construction_mqt_binding",
        "device_circsu2_parameters": "symbolic",
        "native_gates_override": ["sx", "rz", "cz"],
        "timeout_scope": "whole_test_preflight",
        "compilation_timing": "copy_import_lower_compile_to_qc",
        "logical_cpus": 6,
        "cpu_affinity": [1, 3],
        "mapping_overrides": {},
        "compiler_defaults": {
            "seed": None,
            "trials": None,
            "iterations": 2,
            "lookahead": 17,
            "search_memory_limit": 1024,
        },
    }


@pytest.mark.parametrize("backend_name", ["fake_torino", "FakeTorino"])
def test_mqt_fake_backend_discovery_accepts_supported_name_formats(backend_name):
    backend = get_mqt_bench_backend(backend_name)

    assert type(backend).__name__ == "FakeTorino"
    assert backend.num_qubits == 133
    assert backend.two_q_gate_type == "cz"
    assert len(backend.coupling_map.get_edges()) == 300


def test_mqt_synthesizes_symbolic_single_qubit_gates_for_target():
    from benchpress.utilities.backends import FlexibleBackend

    circuit = efficient_su2(2, reps=1, entanglement="circular")
    setup = mqt_prepare_compile(circuit, FlexibleBackend(3, layout="linear"))

    result = setup.compile().to_qc()

    assert "mqt.input_name" in result.ir
    assert "qc.ry" not in result.ir
    assert "qc.rz" in result.ir
    assert "qc.sx" in result.ir

    converted = result.to_qiskit(target=setup.target)
    assert set(converted.parameters) == set(circuit.parameters)
    assert set(converted.count_ops()) <= {"rz", "sx", "x", "cz", "id"}


@pytest.mark.parametrize("output", [OutputFormat.QCO_OPTIMIZED, OutputFormat.QC])
def test_mqt_compile_preserves_unmeasured_circuit_without_mutating_it(output):
    """Target compilation keeps unitary work without observations."""
    from benchpress.utilities.backends import FlexibleBackend

    prog = mqt_import_qasm(
        qasm_str=(
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n'
        )
    )
    assert "measure" not in prog.ir.lower()
    backend = FlexibleBackend(5, layout="linear")
    setup = mqt_prepare_compile(prog, backend)
    assert setup.program is prog
    assert "measure" not in setup.program.ir.lower()

    result = setup.compile(output=output)
    assert isinstance(result, QCProgram if output == OutputFormat.QC else QCOProgram)
    converted = result.to_qiskit(target=setup.target)
    assert not result.is_valid
    assert len(converted.data) > 0
    assert converted.count_ops().get("measure", 0) == 0
    assert converted.num_qubits == backend.num_qubits
    assert len(converted.qregs) == 1
    assert converted.qregs[0].name == "q"
    assert converted.layout is not None
    assert len(converted.layout.final_index_layout()) == 2
    expected = QuantumCircuit(backend.num_qubits)
    expected.h(0)
    expected.cx(0, 1)
    assert Operator.from_circuit(converted).equiv(Operator(expected))


@pytest.mark.parametrize("via_qco", [False, True])
def test_prepared_compile_reuses_validation_and_preserves_input(monkeypatch, via_qco):
    import benchpress.mqt_cc_gym.utils.io as mqt_io
    from benchpress.utilities.backends import FlexibleBackend

    source = QuantumCircuit(2)
    source.h(0)
    source.cx(0, 1)
    source.rz(0.25, 1)
    program = QCProgram.from_qiskit(source)
    if via_qco:
        program = program.to_qco()
    original_ir = program.ir
    native_compile = mqt_io.compile_program
    setup = mqt_prepare_compile(program, FlexibleBackend(2, layout="all-to-all"))
    assert program.ir == original_ir

    def compile_with_payload(candidate, *, target, output, options, copy):
        assert candidate is program
        assert copy is True
        assert output == OutputFormat.QC
        assert target is setup.environment
        assert options is setup.options
        assert target.target.num_sites == setup.target.num_sites
        payload = target.payload_specification
        assert payload.format.format_id == "openqasm"
        assert payload.format.version == ">=3.0.0,<4.0.0"
        assert payload.format.encoding == PayloadEncoding.TEXT
        assert {capability.capability_id for capability in payload.capabilities} == {
            "forward-branching",
            "counted-iteration",
            "conditional-loop",
            "multiway-branching",
            "classical-assignment",
        }
        assert not payload.optional_capabilities_known
        return native_compile(
            candidate, target=target, output=output, options=options, copy=copy
        )

    def fail_if_reprepared(*args, **kwargs):
        pytest.fail("prepared compilation must not repeat validation or target setup")

    monkeypatch.setattr(mqt_io, "_resolve_compiler_target", fail_if_reprepared)
    monkeypatch.setattr(mqt_io, "TargetEnvironment", fail_if_reprepared)
    monkeypatch.setattr(mqt_io, "PayloadSpecification", fail_if_reprepared)
    monkeypatch.setattr(mqt_io, "compile_program", compile_with_payload)
    for _ in range(2):
        result = setup.compile(output=OutputFormat.QC)
        assert isinstance(result, QCProgram)
        converted = result.to_qiskit(target=setup.target)
        assert Operator(converted).equiv(Operator(source))
        assert program.ir == original_ir


def test_hamiltonian_synthesis_is_repeated_inside_compilation(monkeypatch):
    from benchpress.utilities.backends import FlexibleBackend

    definitions = []
    define = PauliEvolutionGate._define

    def record_definition(gate):
        definitions.append(gate)
        define(gate)

    monkeypatch.setattr(PauliEvolutionGate, "_define", record_definition)
    source = mqt_build_hamiltonian_circuit(SparsePauliOp.from_list([("ZZ", 0.5)]))
    setup = mqt_prepare_compile(source, FlexibleBackend(2, layout="all-to-all"))
    assert source.count_ops() == {"PauliEvolution": 1}
    assert mqt_get_num_qubits(source) == 2
    assert not mqt_has_control_flow(source)
    assert not definitions
    expected = QuantumCircuit(2)
    expected.rzz(1.0, 0, 1)
    for round_number in (1, 2):
        result = setup.compile(output=OutputFormat.QC)
        assert len(definitions) == round_number
        assert definitions[-1] is not source.data[0].operation
        assert isinstance(result, QCProgram)
        assert Operator(result.to_qiskit(target=setup.target)).equiv(Operator(expected))


@pytest.mark.parametrize("via_qco", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_mqt_compile_rejects_consumed_program(via_qco, prepared):
    from benchpress.utilities.backends import FlexibleBackend

    program = mqt_import_qasm(qasm_str=_CX_MEASURED)
    if via_qco:
        program = program.to_qco()
    backend = FlexibleBackend(2, layout="all-to-all")
    setup = mqt_prepare_compile(program, backend)
    if via_qco:
        program.to_qc()
    else:
        program.to_qco()
    assert not program.is_valid

    with pytest.raises(ValueError, match="consumed MQT program"):
        setup.compile() if prepared else mqt_prepare_compile(program, backend)


@pytest.mark.parametrize("via_qco", [False, True])
@pytest.mark.parametrize("num_qubits", [0, 2])
def test_mqt_gate_set_compilation_preserves_width(via_qco, num_qubits):
    circuit = QuantumCircuit(num_qubits)
    if num_qubits:
        circuit.x(num_qubits - 1)
    program = QCProgram.from_qiskit(circuit)
    if via_qco:
        program = program.to_qco()

    target = mqt_create_compiler_target(1, basis_gates=["sx", "x", "rz"])
    result = mqt_prepare_compile(program, target).compile()

    assert isinstance(result, QCOProgram)
    assert result.is_valid
    converted = result.to_qc().to_qiskit()
    assert converted.num_qubits == num_qubits
    assert Operator(converted).equiv(Operator(circuit))


def test_mqt_compile_uses_backend_native_gates():
    from benchpress.utilities.backends import FlexibleBackend

    prog = mqt_import_qasm(qasm_str=_CX_MEASURED)
    backend = FlexibleBackend(
        2,
        layout="linear",
        basis_gates=["id", "rz", "sx", "x", "cx"],
    )
    setup = mqt_prepare_compile(prog, backend)
    result = setup.compile()
    converted = result.to_qiskit(target=setup.target)
    assert set(converted.count_ops()) <= set(backend.operation_names) | {"barrier"}
    assert converted.count_ops().get("cx", 0) >= 1


@pytest.mark.parametrize("extra", ["custom", "unsupported_bounds"])
def test_mqt_backend_omits_unsupported_extras_unless_requested(monkeypatch, extra):
    from benchpress.config import Configuration
    from benchpress.mqt_cc_gym.utils.validation import mqt_circuit_validation
    from benchpress.utilities.backends import FlexibleBackend
    from qiskit.circuit import Gate, Parameter
    from qiskit.circuit.library import RZZGate

    backend = FlexibleBackend(2, layout="linear", basis_gates=["u", "cx"])
    unsupported = {
        "custom": Gate("provider_gate", 2, []),
        "unsupported_bounds": RZZGate(Parameter("angle")),
    }[extra]
    name = unsupported.name
    backend.target.add_instruction(
        unsupported,
        angle_bounds=[(0, 0.25)] if extra == "unsupported_bounds" else None,
    )
    program = mqt_import_qasm(qasm_str=_CX_MEASURED)
    monkeypatch.setitem(Configuration.options, "mqt-cc", {})
    with pytest.warns(UserWarning, match=name):
        setup = mqt_prepare_compile(program, backend)
    assert mqt_circuit_validation(setup.compile(), backend, target=setup.target)

    monkeypatch.setitem(
        Configuration.options, "mqt-cc", {"native_gates": ["u", "cx", name]}
    )
    with pytest.raises(ValueError, match=name):
        mqt_prepare_compile(program, backend)


@pytest.mark.parametrize("num_qubits", [1, 3])
def test_mqt_manipulation_basis_synthesis_preserves_logical_wires(num_qubits):
    from benchpress.mqt_cc_gym.manipulate.test_manipulate import (
        _basis_environment,
        _synthesize,
    )

    circuit = QuantumCircuit(num_qubits, global_phase=0.25)
    circuit.x(0)
    if num_qubits == 3:
        circuit.h(2)
        circuit.swap(0, 2)  # Qubit 1 remains idle.
    program = QCProgram.from_qiskit(circuit)
    original_ir = program.ir
    environment = _basis_environment(program, ["rz", "sx", "x", "cz"])

    assert not environment.target.has_device_constraints
    for _ in range(2):
        result = _synthesize(program, environment)
        assert isinstance(result, QCProgram)
        converted = result.to_qiskit(target=environment.target)
        assert converted.num_qubits == num_qubits
        assert converted.layout is None
        assert Operator(converted).data == pytest.approx(
            Operator(circuit).data, abs=1e-10
        )
        assert program.is_valid
        assert program.ir == original_ir


def test_mqt_compile_supports_backend_without_coupling_map():

    prog = mqt_import_qasm(qasm_str=_CX_MEASURED)
    backend = Target.from_configuration(
        num_qubits=2, basis_gates=["rz", "sx", "x", "cz", "measure", "reset"]
    )
    result = mqt_prepare_compile(prog, backend).compile()
    assert "qco." in result.ir


@pytest.mark.parametrize(
    "source, width",
    [
        ("qubit[2] a; qubit[3] b; x a[0]; x b[2];", 5),
        ("qubit a; qubit b; x a; x b;", 2),
        ("qubit a; qubit[2] b; x a; x b[1];", 3),
    ],
)
def test_mqt_qubit_count_preserves_allocations_after_lowering(source, width):
    program = mqt_import_qasm(
        qasm_str='OPENQASM 3.0; include "stdgates.inc"; ' + source
    )
    lowered = program.to_qco(copy=True)
    assert mqt_get_num_qubits(program) == mqt_get_num_qubits(lowered) == width
    target = CompilerTarget(
        width - 1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    for input_program in (program, lowered, QuantumCircuit(width)):
        with pytest.raises(ValueError, match=f"Circuit has {width} qubits"):
            mqt_prepare_compile(input_program, target)


def test_mqt_compile_rejects_circuit_wider_than_backend():
    from benchpress.utilities.backends import FlexibleBackend

    prog = mqt_import_qasm(
        qasm_str=('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nx q[2];\n')
    )
    with pytest.raises(ValueError, match="3 qubits.*backend has 2"):
        mqt_prepare_compile(prog, FlexibleBackend(2, layout="linear")).compile()


def test_mqt_circuit_validation_accepts_mapped_linear_circuit():
    from benchpress.mqt_cc_gym.utils.validation import mqt_circuit_validation
    from benchpress.utilities.backends import FlexibleBackend

    prog = mqt_import_qasm(qasm_str=_CX_MEASURED)
    backend = FlexibleBackend(5, layout="linear")
    setup = mqt_prepare_compile(prog, backend)
    result = setup.compile()
    exported = result.to_qiskit(target=setup.target, copy=True)
    assert exported.num_qubits == backend.num_qubits
    assert len(exported.qregs) == 1
    assert exported.qregs[0].name == "q"
    assert exported.layout is not None
    assert len(exported.layout.final_index_layout()) == 2
    assert len(exported.data) >= 1
    assert mqt_circuit_validation(result, backend, target=setup.target) is True


def test_mqt_circuit_validation_accepts_reversed_cz_edge():
    from benchpress.mqt_cc_gym.utils.validation import mqt_circuit_validation

    circuit = QuantumCircuit(2)
    circuit.cz(0, 1)
    backend = SimpleNamespace(
        coupling_map=CouplingMap([(1, 0)]),
        operation_names=["cz"],
        two_q_gate_type="cz",
    )
    assert mqt_circuit_validation(circuit, backend) is True


def test_mqt_circuit_validation_rejects_bare_edges():
    from benchpress.mqt_cc_gym.utils.validation import mqt_circuit_validation
    from benchpress.utilities.backends import FlexibleBackend

    prog = mqt_import_qasm(qasm_str=_CX_MEASURED)
    backend = FlexibleBackend(2, layout="linear")
    result = mqt_prepare_compile(prog, backend).compile()
    with pytest.raises(TypeError, match="BackendV2-compatible"):
        mqt_circuit_validation(result, [(0, 1)])


class _Bench:
    def __init__(self):
        self.extra_info = {}


def test_mqt_output_circuit_properties_named_twoq_gate():
    from benchpress.mqt_cc_gym.utils.io import mqt_record_output_properties
    from benchpress.utilities.backends import FlexibleBackend

    prog = mqt_import_qasm(qasm_str=_CX_MEASURED)
    backend = FlexibleBackend(5, layout="linear")
    setup = mqt_prepare_compile(prog, backend)
    result = setup.compile()
    bench = _Bench()
    two_q = backend.two_q_gate_type
    mqt_record_output_properties(result, two_q, bench, target=setup.target)
    assert bench.extra_info["output_num_qubits"] == backend.num_qubits
    assert isinstance(bench.extra_info["output_circuit_operations"], dict)
    assert bench.extra_info["output_gate_count_2q"] >= 1
    assert bench.extra_info["output_depth_2q"] >= 1


@pytest.mark.parametrize("via_qco", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_mqt_inspection_helpers(via_qco, dynamic):
    source = QuantumCircuit(3, 1)
    source.h(0)
    source.cx(0, 1)
    source.measure(0, 0)
    if dynamic:
        with source.if_test((source.clbits[0], 1)):
            source.x(2)
    program = QCProgram.from_qiskit(source)
    if via_qco:
        program = program.to_qco()
    original_ir = program.ir
    assert mqt_get_num_qubits(program) == source.num_qubits
    assert mqt_has_control_flow(program) == dynamic
    for circuit in (source, program):
        benchmark = SimpleNamespace(extra_info={})
        mqt_record_input_properties(circuit, benchmark)
        assert benchmark.extra_info == {
            "input_num_qubits": source.num_qubits,
            "input_has_control_flow": dynamic,
        }

    assert program.ir == original_ir


def test_mqt_inspection_rejects_unknown_width():
    program = SimpleNamespace(inspect=lambda: SimpleNamespace(num_qubits=None))
    with pytest.raises(ValueError, match="unknown quantum capacity"):
        mqt_get_num_qubits(program)


@pytest.mark.parametrize("output", [OutputFormat.QCO_OPTIMIZED, OutputFormat.QC])
def test_dynamic_compile_and_export(output):
    from benchpress.utilities.backends import FlexibleBackend

    program = mqt_import_qasm(
        qasm_str='OPENQASM 3.0; include "stdgates.inc"; '
        "qubit[2] q; bit[2] c; x q[0]; c = measure q; "
        "if (c == 1) { x q[1]; } c = measure q;"
    )
    setup = mqt_prepare_compile(
        program, FlexibleBackend(2, layout="linear", control_flow=True)
    )
    exported = setup.compile(output=output).to_qiskit(target=setup.target)
    assert QCProgram.from_qiskit(exported).to_qco().sample(shots=1, seed=1) == {"11": 1}
