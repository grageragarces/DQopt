import sys

from numpy.random import default_rng
from qiskit import transpile
from qiskit.circuit.library import QuantumVolume
from qiskit.quantum_info import process_fidelity, Operator

seed = default_rng(2024)


def test_optimize():
    circuit = QuantumVolume(2, seed=seed)
    gates = ["u", "rzz"]
    transpiled = transpile(
        circuit,
        basis_gates=gates,
        optimization_level=3,
        seed_transpiler=seed_transpiler(),
    )
    optimized = transpile(
        transpiled,
        basis_gates=gates,
        optimization_level=3,
        approximation_degree=0.99,
        seed_transpiler=seed_transpiler(),
        optimization_method="cognac",
    )
    assert optimized.count_ops()["rzz"] < transpiled.count_ops()["rzz"]


def test_fidelity(gates: list):
    circuit = QuantumVolume(2, seed=seed)
    optimized = transpile(
        circuit,
        basis_gates=gates,
        optimization_level=3,
        approximation_degree=0.99,
        seed_transpiler=seed_transpiler(),
        optimization_method="cognac",
    )
    assert process_fidelity(Operator(optimized), Operator(circuit)) > 0.9
    assert optimized.count_ops().keys() <= set(gates)


def seed_transpiler() -> int:
    return int(seed.integers(sys.maxsize, endpoint=True))


def pytest_generate_tests(metafunc):
    if "gates" in metafunc.fixturenames:
        metafunc.parametrize(
            "gates",
            [
                ["rzz", "u"],
                ["re", "sx", "x", "rz"],
                ["re", "u"],
                ["rzz", "rx", "ry", "rz"],
            ],
        )
