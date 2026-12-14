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
# Modified in 2026 for native instruction validation.
"""Circuit validation for mqt-cc MLIR programs."""

from qiskit import QuantumCircuit
from qiskit.transpiler import Target


def mqt_circuit_validation(circuit, backend, *, target=None):
    """Validate that a compiled mqt-cc program matches backend basis and topology.

    Conversion failures remain validation failures. Silently falling back to
    partial IR checks would make mqt-cc results incomparable with other gyms.

    Parameters:
        circuit: ``QCProgram``, ``QCOProgram``, or ``QuantumCircuit``
        backend: BackendV2-compatible target (must expose ``operation_names``,
            ``coupling_map``, and ``two_q_gate_type``)
        target: optional ``CompilerTarget`` used for target-aware physical
            Qiskit export
    """
    if not hasattr(backend, "operation_names") or not hasattr(backend, "coupling_map"):
        raise TypeError(
            "mqt_circuit_validation requires a BackendV2-compatible backend, "
            f"got {type(backend)!r}"
        )

    qiskit_circuit = (
        circuit
        if isinstance(circuit, QuantumCircuit)
        else circuit.to_qiskit(target=target)
    )
    backend_ops = set(backend.operation_names)
    cmap = backend.coupling_map
    # Query the backend's directed graph in place. Copying all edges (and
    # reverse CZ edges) costs quadratic space on fully connected targets.
    has_edge = None if cmap is None else cmap.graph.has_edge
    two_q_gate_type = backend.two_q_gate_type
    backend_target = getattr(backend, "target", None)
    # Scope successes to one output so mutations between calls remain visible.
    supported_sites = set()

    def validate(block, sites):
        site_for = dict(zip(block.qubits, sites, strict=True))
        for instruction in block.data:
            name = instruction.name
            if name == "barrier":
                continue
            if name not in backend_ops:
                raise ValueError(f"Circuit has gates outside backend basis set: {name}")
            qubits = instruction.qubits
            if len(qubits) == 1:
                physical = (site_for[qubits[0]],)
            elif len(qubits) == 2:
                physical = (site_for[qubits[0]], site_for[qubits[1]])
            else:
                physical = tuple(map(site_for.__getitem__, qubits))
            parameters = instruction.params
            control_flow = instruction.is_control_flow()
            # Always check angles and traverse every control-flow block.
            cacheable = not parameters and not control_flow
            if cacheable and (name, physical) in supported_sites:
                continue
            if name == two_q_gate_type and has_edge is not None:
                adjacent = len(physical) == 2 and (
                    has_edge(*physical) or (name == "cz" and has_edge(*physical[::-1]))
                )
                if not adjacent:
                    raise ValueError(f"2Q gate edge {physical} not in backend topology")
            if isinstance(backend_target, Target):
                supported = backend_target.instruction_supported(
                    operation_name=name,
                    qargs=physical,
                    parameters=parameters,
                )
                if not supported and name == "cz":
                    supported = backend_target.instruction_supported(
                        operation_name=name,
                        qargs=physical[::-1],
                        parameters=parameters,
                    )
                if not supported:
                    raise ValueError(
                        f"Backend does not support {name} on sites {physical}"
                    )
            if cacheable:
                supported_sites.add((name, physical))
            if control_flow:
                for child in instruction.operation.blocks:
                    validate(child, physical)

    validate(qiskit_circuit, tuple(range(qiskit_circuit.num_qubits)))
    return True
