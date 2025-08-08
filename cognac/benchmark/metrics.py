import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from math import pi
from qiskit import (
    QuantumCircuit,
    QuantumRegister,
    transpile,
    schedule,
    ClassicalRegister,
    QiskitError,
)
from qiskit.circuit import Bit, Qubit, Clbit, SessionEquivalenceLibrary
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.providers import BackendV2
from qiskit.quantum_info import Operator, process_fidelity
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import BasisTranslator, Optimize1qGates
from qiskit_ibm_runtime import QiskitRuntimeService

from cognac.gates import add_re_gates, add_rx_gates
from cognac.wrap import Wrap2, WrapZ
from database import Entry


def circuit_stats(
    result: Path, time: float, schedule_depth: bool, target: Optional[Path]
) -> Entry:
    compiled = QuantumCircuit.from_qasm_file(str(result))
    count: dict = compiled.count_ops()
    gates = count.get("rzz", 0) + count.get("cx", 0) + count.get("ecr", 0)
    weighted = _weighted(compiled)
    if schedule_depth:
        try:
            depth = scheduled_depth(compiled)
        except QiskitError:
            depth = None
    else:
        depth = None
    if target:
        target_circuit = QuantumCircuit.from_qasm_file(str(target))
        fidelity = transpile_fidelity(compiled, target_circuit)
    else:
        fidelity = None
    return Entry(str(result), time, gates, weighted, depth, fidelity)


def _weighted(circuit: QuantumCircuit):
    result = len(circuit.get_instructions("cx")) + len(circuit.get_instructions("ecr"))
    durations = []
    for op, _, _ in list(circuit.get_instructions("rzz")) + list(
        circuit.get_instructions("rxx")
    ):
        (theta,) = op.params
        duration = abs(((theta + pi / 2) % pi) * 2 / pi - 1)
        result += duration
        durations.append(duration)
    return result


_service: Optional[QiskitRuntimeService] = None


def _get_qiskit_service():
    global _service
    if _service:
        return _service
    _service = QiskitRuntimeService(channel="ibm_quantum")
    return _service


def scheduled_depth(c: QuantumCircuit) -> int:
    service = _get_qiskit_service()
    backend = service.backend("ibm_sherbrooke")  # TODO make configurable
    properties = backend.properties()
    assert isinstance(backend, BackendV2)
    add_re_gates(backend, properties)
    add_rx_gates(backend, properties)

    normalize = PassManager(
        [
            BasisTranslator(SessionEquivalenceLibrary, ["rz", "rx", "rzz"]),
            Wrap2(),
            BasisTranslator(SessionEquivalenceLibrary, ["rz", "rx", "rzz"]),
            Optimize1qGates(["rz", "rx"]),
            BasisTranslator(SessionEquivalenceLibrary, ["rz", "rx", "rzz"]),
            WrapZ(),
        ]
    )

    print(f"c: {c.count_ops()}")
    t0 = transpile(
        c,
        basis_gates=["rz", "rx", "rzz"],
        layout_method="trivial",
        routing_method="none",
        coupling_map=backend.coupling_map,
    )
    print(f"t0: {t0.count_ops()}")
    t1 = normalize.run(t0)
    print(f"t1: {t1.count_ops()}")
    t = transpile(
        t1,
        basis_gates=["rz", "rx", "re"],
        layout_method="trivial",
        routing_method="none",
        coupling_map=backend.coupling_map,
    )
    print(f"t: {t.count_ops()}")

    return schedule(t, backend).duration


def transpile_fidelity(
    transpiled: QuantumCircuit, original: QuantumCircuit
) -> Optional[float]:
    transpiled_op = circuit_to_operator(transpiled)
    original_op = circuit_to_operator(original)
    if transpiled_op.dim != original_op.dim:
        warnings.warn("Dimensions do not match!")
        return None
    return process_fidelity(transpiled_op, original_op)


def circuit_to_operator(circ: QuantumCircuit) -> Operator:
    return Operator(prune_idle(circ))


def prune_idle(circuit: QuantumCircuit) -> QuantumCircuit:
    dag = circuit_to_dag(circuit.remove_final_measurements(False))

    key = Key(circuit)
    idle = frozenset(dag.idle_wires())
    active_qubits = list(set(dag.qubits) - idle)
    active_qubits.sort(key=key)
    active_bits = list(set(dag.clbits) - idle)
    active_bits.sort(key=key)

    quantum_reg = QuantumRegister(bits=active_qubits)
    classical_reg = ClassicalRegister(bits=active_bits)
    dag.add_qreg(quantum_reg)
    dag.add_creg(classical_reg)

    for wire in tuple(dag.idle_wires()):
        if isinstance(wire, Qubit):
            dag.remove_qubits(wire)
        else:
            assert isinstance(wire, Clbit)
            dag.remove_clbits(wire)

    return dag_to_circuit(dag)


@dataclass(frozen=True)
class Key(Callable[[Bit], int]):
    circuit: QuantumCircuit

    def __call__(self, bit: Bit) -> int:
        index, _ = self.circuit.find_bit(bit)
        return index
