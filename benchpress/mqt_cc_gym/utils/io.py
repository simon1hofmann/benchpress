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
"""I/O and compile helpers for the mqt-cc gym."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

from mqt.core.mlir import (
    CompilationOptions,
    CompilerTarget,
    OutputFormat,
    PayloadSpecification,
    QCOProgram,
    QCProgram,
    TargetEnvironment,
    compile_program,
)
from mqt.core.qdmi import ProgramFormat
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.transpiler import Target

from benchpress.config import Configuration


def mqt_import_qiskit(circuit: QuantumCircuit) -> QCProgram:
    """Import a Qiskit circuit into mqt-cc's QC dialect."""
    return QCProgram.from_qiskit(circuit)


def mqt_import_qasm(qasm_file=None, *, qasm_str=None) -> QCProgram:
    """Import OpenQASM 2 or 3 into mqt-cc without recording benchmark metrics."""
    if (qasm_file is None) == (qasm_str is None):
        raise ValueError("Provide exactly one of qasm_file or qasm_str")
    if qasm_file is not None:
        return QCProgram.from_openqasm_file(qasm_file)
    return QCProgram.from_openqasm_str(qasm_str)


def mqt_has_control_flow(program) -> bool:
    """Whether a parsed program contains structured classical control flow."""
    if isinstance(program, QuantumCircuit):
        return program.has_control_flow_op()
    return program.inspect().has_control_flow


def mqt_load_qasm(qasm_file, benchmark):
    """Import OpenQASM and record load time and input metrics for mqt-cc."""
    start = perf_counter()
    program = mqt_import_qasm(qasm_file)
    stop = perf_counter()
    benchmark.extra_info["qasm_load_time"] = stop - start
    mqt_record_input_properties(program, benchmark)
    return program


def mqt_build_hamiltonian_circuit(sparse_op, label=None, evo_time=1):
    """Keep Hamiltonian evolution opaque until import inside timed compilation."""
    qc = QuantumCircuit(sparse_op.num_qubits)
    qc.append(
        PauliEvolutionGate(sparse_op, time=evo_time, label=label),
        qargs=range(sparse_op.num_qubits),
    )
    return qc


def mqt_get_num_qubits(program) -> int:
    """Return declared quantum capacity; reject unknown widths."""
    if isinstance(program, QuantumCircuit):
        return program.num_qubits
    width = program.inspect().num_qubits
    if width is None:
        raise ValueError("MQT program has unknown quantum capacity")
    return width


def mqt_record_input_properties(circuit, benchmark):
    if isinstance(circuit, QuantumCircuit):
        width = circuit.num_qubits
        has_control_flow = mqt_has_control_flow(circuit)
    else:
        inspection = circuit.inspect()
        width = inspection.num_qubits
        if width is None:
            raise ValueError("MQT program has unknown quantum capacity")
        has_control_flow = inspection.has_control_flow
    benchmark.extra_info["input_num_qubits"] = width
    benchmark.extra_info["input_has_control_flow"] = has_control_flow


def _two_qubit_depth(circuit, gate, operations):
    """Count entangling layers across gates, barriers and measurements."""
    if circuit.num_vars or "store" in operations:
        # Qiskit resolves dependencies through classical expressions.
        return circuit.depth(filter_function=lambda inst: inst.name == gate)

    depths = dict.fromkeys(circuit.qubits, 0)
    depths.update(dict.fromkeys(circuit.clbits, 0))
    for inst in circuit.data:
        # Measurements into the same bit can synchronize distinct qubits.
        wires = inst.qubits + inst.clbits
        if len(wires) == 2:
            a, b = wires
            depths[a] = depths[b] = max(depths[a], depths[b]) + (inst.name == gate)
        elif len(wires) > 2:
            level = max(map(depths.__getitem__, wires))
            for wire in wires:
                depths[wire] = level
    return max(depths.values(), default=0)


def mqt_record_output_properties(circuit, two_qubit_gate, benchmark, *, target=None):
    """Record native output metrics, counting each control-flow block once."""
    qc = (
        circuit
        if isinstance(circuit, QuantumCircuit)
        else circuit.to_qiskit(target=target)
    )
    operations = Counter()
    has_control_flow = False

    def count(block):
        nonlocal has_control_flow
        operations.update(block.count_ops())
        if not block.has_control_flow_op():
            return
        has_control_flow = True
        for instruction in block.data:
            blocks = getattr(instruction.operation, "blocks", ())
            if blocks:
                for child in blocks:
                    count(child)

    count(qc)
    exclude_comparison = has_control_flow or benchmark.extra_info.get(
        "input_has_control_flow", False
    )
    benchmark.extra_info["output_num_qubits"] = qc.num_qubits
    benchmark.extra_info["output_circuit_operations"] = dict(operations)
    gate_count = operations.get(two_qubit_gate, 0)
    benchmark.extra_info["output_gate_count_2q"] = (
        None if exclude_comparison else gate_count
    )
    benchmark.extra_info["output_depth_2q"] = (
        None if exclude_comparison else _two_qubit_depth(qc, two_qubit_gate, operations)
    )
    if exclude_comparison:
        # Other gyms do not consistently count nested blocks. Keep the raw
        # count separate so standard cross-tool metrics fail closed.
        benchmark.extra_info["output_static_gate_count_2q"] = gate_count
        benchmark.extra_info["control_flow_metrics"] = (
            "static_counts_all_blocks_not_cross_tool_comparable"
        )


def _resolve_basis_gates(backend=None):
    """Resolve the explicit basis, or let Core select usable backend operations."""
    gates = Configuration.options.get("mqt-cc", {}).get("native_gates")
    if gates is None:
        if backend is not None:
            return None
        return list(
            Configuration.options.get("general", {}).get(
                "basis_gates", ["sx", "x", "rz", "cz"]
            )
        )
    gates = (
        [gate.strip() for gate in gates.split(",") if gate.strip()]
        if isinstance(gates, str)
        else list(gates)
    )
    if backend is not None:
        gates += [
            gate for gate in ("measure", "reset") if gate in backend.operation_names
        ]
    return gates


def mqt_create_compiler_target(num_qubits, basis_gates=None):
    """Describe native-basis synthesis without device placement or capacity."""
    gates = list(basis_gates) if basis_gates is not None else _resolve_basis_gates()
    target = Target.from_configuration(
        basis_gates=list(dict.fromkeys([*gates, "measure", "reset"])),
        num_qubits=int(num_qubits),
    )
    return CompilerTarget.for_gate_set(
        CompilerTarget.NativeOperations.from_qiskit(
            target, operation_names=target.operation_names
        )
    )


def _resolve_compiler_target(program, backend):
    """Resolve and validate the immutable target used by timed compilation."""
    logical_qubits = (
        mqt_get_num_qubits(program)
        if isinstance(program, (QCProgram, QCOProgram, QuantumCircuit))
        else 0
    )
    if isinstance(backend, CompilerTarget):
        target = backend
        if target.has_device_constraints and logical_qubits > target.num_sites:
            raise ValueError(
                f"Circuit has {logical_qubits} qubits, but target has "
                f"{target.num_sites}"
            )
        return target

    num_qubits = int(backend.num_qubits)
    if logical_qubits > num_qubits:
        raise ValueError(
            f"Circuit has {logical_qubits} qubits, but backend has {num_qubits}"
        )
    return CompilerTarget.from_qiskit(
        backend, operation_names=_resolve_basis_gates(backend)
    )


@dataclass(frozen=True)
class _PreparedMQTCompile:
    """Validated input and target for repeated compilation.

    The caller must not mutate or consume ``program`` while this setup is in
    use. Each compilation preserves the input; lowering remains inside the timer.
    """

    program: object
    environment: TargetEnvironment
    options: CompilationOptions

    @property
    def target(self):
        return self.environment.target

    def compile(self, *, output=OutputFormat.QCO_OPTIMIZED):
        """Compile a fresh native program without repeating target setup."""
        if (
            isinstance(self.program, (QCProgram, QCOProgram))
            and not self.program.is_valid
        ):
            raise ValueError("Cannot compile a consumed MQT program")
        # Typed inputs are copied by the compiler. Copy Qiskit inputs here so
        # cached lazy gate definitions cannot skip synthesis in later samples.
        program = self.program
        if isinstance(program, QuantumCircuit):
            program = program.copy()
        return compile_program(
            program,
            target=self.environment,
            output=output,
            options=self.options,
            copy=True,
        )


def mqt_prepare_compile(program, backend) -> _PreparedMQTCompile:
    """Validate input and prepare target metadata outside a benchmark timer."""
    if isinstance(program, (QCProgram, QCOProgram)) and not program.is_valid:
        raise ValueError("Cannot compile a consumed MQT program")
    target = _resolve_compiler_target(program, backend)
    # Describe the output format, not the backend's dynamic execution support.
    # Qiskit export outside the timer checks actual output compatibility.
    environment = TargetEnvironment(
        target,
        PayloadSpecification.from_program_format(ProgramFormat.QASM3),
    )
    options = CompilationOptions()
    settings = Configuration.options.get("mqt-cc", {})
    for name in ("trials", "iterations"):
        if f"mapping_{name}" in settings:
            setattr(options.mapping, name, settings[f"mapping_{name}"])
    return _PreparedMQTCompile(program, environment, options)
