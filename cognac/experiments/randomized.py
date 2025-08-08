import operator
from functools import reduce
from math import pi
from tempfile import NamedTemporaryFile

import bqskit
import numpy as np
from bqskit import MachineModel, Circuit
from bqskit.compiler import Compiler, GateSet
from bqskit.ir.gates import U3Gate, RZZGate, CNOTGate
from numpy.random import default_rng
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit import Instruction
from qiskit.converters import circuit_to_dag
from qiskit.providers import Job, BackendV2
from qiskit.quantum_info import (
    random_unitary,
    Operator,
    process_fidelity,
    random_clifford,
)
from qiskit.transpiler import PassManager, CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerJob
from qiskit_ibm_provider import IBMProvider
from qiskit_ibm_runtime.fake_provider import FakeOsaka

from cognac.gates import add_re_gates
from cognac.optimize import OptimizeController, prune_idle
from cognac.wrap import Wrap2


def main():
    # clifford = random_clifford(4, 2024).to_matrix()

    random = default_rng(202406)

    backend = FakeOsaka()
    # experiment = StandardRB((92, 101, 102, 103), (5,), backend, 1, random)
    # (circuit,) = experiment.circuits()
    # assert isinstance(circuit, QuantumCircuit)

    unitaries = [random_unitary(2**3, seed(random)).to_matrix() for _ in range(3)]
    # unitaries = [random_clifford(3, seed(random)).to_matrix() for _ in range(3)]
    product = reduce(operator.matmul, reversed(unitaries))
    unitaries.append(product.conj().transpose())

    discrete_circuit = QuantumCircuit(3)
    continuous_circuit = QuantumCircuit(3)
    # for unitary in unitaries:
    #     circuit.unitary(unitary, (0, 1, 2))
    #     circuit.barrier()
    # for instruction in circuit:
    #     assert isinstance(instruction, CircuitInstruction)
    #     op = instruction.operation
    #     assert isinstance(op, Instruction)
    #     if op.name.startswith("Clifford"):
    #         unitaries.append(Operator(op).to_matrix())

    coupling = [(0, 1), (1, 2)]
    discrete_model = MachineModel(3, coupling, GateSet([U3Gate(), CNOTGate()]))
    continuous_model = MachineModel(3, coupling, GateSet([U3Gate(), RZZGate()]))

    with Compiler() as compiler:
        for unitary in unitaries:
            compiled = bqskit.compile(
                unitary,
                discrete_model,
                compiler=compiler,
                seed=seed(random),
            )
            qiskit1 = bqskit_to_qiskit(compiled)
            print(qiskit1.count_ops())
            discrete_circuit.compose(qiskit1, inplace=True)
            discrete_circuit.barrier()

            optimized = bqskit.compile(
                compiled,
                continuous_model,
                compiler=compiler,
                seed=seed(random),
            )
            qiskit2 = bqskit_to_qiskit(optimized)
            wrapped = transpile(
                PassManager([Wrap2()]).run(qiskit2),
                basis_gates=["rz", "x", "sx", "rzz"],
            )
            print(wrapped.count_ops())
            continuous_circuit.compose(wrapped, inplace=True)
            continuous_circuit.barrier()

    qasm2.dump(discrete_circuit, "discrete.qasm")
    qasm2.dump(continuous_circuit, "continuous.qasm")

    discrete_circuit.measure_all()
    transpiled = transpile(
        discrete_circuit,
        backend,
        routing_method="none",
        seed_transpiler=seed(random),
        optimization_level=3,
    )
    job: AerJob = backend.run(transpiled)
    job.wait_for_final_state()
    print(job.result())

    # print(len(experiment.circuits()))
    #
    # circuit = QuantumCircuit(4)
    # circuit.unitary(clifford, (0, 1, 2, 3))
    # compiled = transpile(circuit, backend, seed_transpiler=2024, optimization_level=3)
    # for op in compiled:
    #     assert isinstance(op, CircuitInstruction)
    #     print(op.qubits)


def bqskit_to_qiskit(c: Circuit) -> QuantumCircuit:
    with NamedTemporaryFile(suffix=".qasm") as file:
        # print(f"using temporary file {file.name}")
        c.save(file.name)
        return QuantumCircuit.from_qasm_file(file.name)


def seed(random: np.random.Generator) -> int:
    return int(random.integers(2**32))


def load():
    random = default_rng(2024)
    circuit = QuantumCircuit.from_qasm_file("discrete.qasm")
    transpiled = transpile(
        circuit,
        basis_gates=["u", "rzz"],
        routing_method="none",
        coupling_map=[[0, 1], [1, 2]],
        seed_transpiler=seed(random),
        optimization_level=3,
    )

    print(f"discrete total duration: {total_duration(transpiled)}")

    bqskit_circuit = QuantumCircuit.from_qasm_file("continuous.qasm")
    print(f"bqskit total duration: {total_duration(bqskit_circuit)}")

    passes = PassManager(
        [
            OptimizeController([3], 100_000_000),
        ]
    )

    result: QuantumCircuit = passes.run(transpiled)
    qasm2.dump(result, "shorter.qasm")

    print(f"cognac total duration: {total_duration(result)}")


def submit():
    provider = IBMProvider(instance="ibm-q-ornl/ornl/csc572")
    backend = provider.get_backend("ibm_osaka")
    properties = backend.properties()
    assert isinstance(backend, BackendV2)
    add_re_gates(backend, properties)
    original = QuantumCircuit.from_qasm_file("discrete.qasm")
    original.measure_active()
    # layout = [65, 66, 67]
    # layout = [24, 25, 26]
    # layout = [98, 99, 100]
    # layout = [11, 12, 13]
    layout = [94, 95, 96]
    transpiled_original = transpile(original, backend, initial_layout=layout)
    bqskit_circuit = QuantumCircuit.from_qasm_file("continuous.qasm")
    bqskit_circuit.measure_active()
    cognac_circuit = QuantumCircuit.from_qasm_file("shorter.qasm")
    cognac_circuit.measure_active()
    circuits = [bqskit_circuit, cognac_circuit]
    rng = default_rng(2024)
    routed = transpile(
        circuits,
        backend,
        seed_transpiler=seed(rng),
        basis_gates=["u", "rzz"],
        optimization_level=3,
        # routing_method="none",
        initial_layout=layout,
        coupling_map=backend.coupling_map,
    )
    transpiled = [transpiled_original] + transpile(
        routed,
        backend,
        seed_transpiler=seed(rng),
        basis_gates=["rz", "sx", "re"],
        layout_method="trivial",
        routing_method="none",
    )
    empty = QuantumCircuit(3)
    for circuit in transpiled:
        print(circuit.count_ops())
        unmeasured = circuit.remove_final_measurements(inplace=False)
        pruned = prune_idle(unmeasured)
        op = Operator(pruned)
        print(process_fidelity(op, Operator(empty)))

    job = backend.run(transpiled)
    job.wait_for_final_state()
    print(job.result())


def total_duration(circuit: QuantumCircuit):
    result = 0
    durations = []
    for op, _, _ in circuit.get_instructions("rzz"):
        assert isinstance(op, Instruction)
        (theta,) = op.params
        duration = abs(((theta + pi / 2) % pi) * 2 / pi - 1)
        result += duration
        durations.append(duration)
    # print(*durations)
    return result


if __name__ == "__main__":
    submit()
