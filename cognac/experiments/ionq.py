from collections import defaultdict
from copy import deepcopy
from math import pi

from qiskit import QuantumCircuit
from qiskit.circuit import (
    SessionEquivalenceLibrary,
    Parameter,
    Operation,
    Barrier,
    Measure,
    Qubit,
)
from qiskit.circuit.library import SXGate, XGate, RXXGate, RZGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import (
    PassManager,
    PassManagerConfig,
    TransformationPass,
    TranspilerError,
)
from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
    BasisTranslatorPassManager,
)
from qiskit_ionq import GPI2Gate, GPIGate, MSGate


def ionq_translation() -> PassManager:
    sx_circuit = QuantumCircuit(1)
    sx_circuit.append(GPI2Gate(0), (0,))
    SessionEquivalenceLibrary.add_equivalence(SXGate(), sx_circuit)

    x_circuit = QuantumCircuit(1)
    x_circuit.append(GPIGate(0), (0,))
    SessionEquivalenceLibrary.add_equivalence(XGate(), x_circuit)

    theta = Parameter("theta")
    rxx_circuit = QuantumCircuit(2)
    rxx_circuit.append(MSGate(0, 0, theta / (2 * pi)), (0, 1))
    SessionEquivalenceLibrary.add_equivalence(RXXGate(theta), rxx_circuit)

    translation = BasisTranslatorPassManager().pass_manager(
        PassManagerConfig(basis_gates=["rz", "gpi", "gpi2", "ms"])
    )
    translation.append([VirtualizeZ(), WrapAngles()])
    return translation


class WrapAngles(TransformationPass):
    def run(self, dag: DAGCircuit):
        for node in list(dag.topological_op_nodes()):
            op: Operation = node.op
            if isinstance(op, GPIGate):
                (phi,) = op.params
                phi %= 1
                new_op = GPIGate(phi)
            elif isinstance(op, GPI2Gate):
                (phi,) = op.params
                phi %= 1
                new_op = GPI2Gate(phi)
            elif isinstance(op, MSGate):
                phi0, phi1, theta = op.params
                phi0 %= 1.0
                phi1 %= 1.0
                assert 0 <= theta <= 0.25  # TODO
                new_op = MSGate(phi0, phi1, theta)
            elif isinstance(op, (Barrier, Measure)):
                continue
            else:
                raise ValueError(f"Unexpected op {op.name}")
            dag.substitute_node(node, new_op, inplace=True)


class VirtualizeZ(TransformationPass):
    def run(self, dag: DAGCircuit):
        phase = defaultdict(float)
        for node in dag.topological_op_nodes():
            op: Operation = node.op
            qubits: tuple = node.qargs
            if isinstance(op, RZGate):
                (theta,) = op.params
                (qubit,) = qubits
                assert isinstance(qubit, Qubit)
                phase[qubit] -= theta / (2 * pi)
                dag.remove_op_node(node)
            elif isinstance(op, (GPIGate, GPI2Gate)):
                (phi,) = op.params
                (qubit,) = qubits
                new_op = deepcopy(op)
                new_op.params = (phi + phase[qubit],)
                dag.substitute_node(node, new_op)
            elif isinstance(op, MSGate):
                (phi0, phi1, theta) = op.params
                (qubit0, qubit1) = qubits
                new_op = deepcopy(op)
                new_op.params = (phi0 + phase[qubit0], phi1 + phase[qubit1], theta)
                dag.substitute_node(node, new_op)
            elif not isinstance(op, (Barrier, Measure)):
                raise TranspilerError(f"Unable to handle op {op}")
