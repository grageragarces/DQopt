from unittest import TestCase, main

from numpy import kron, ndarray
from numpy.random import default_rng
from numpy.testing import assert_allclose
from qiskit.quantum_info import random_unitary

from cognac.skeleton import GateMatrix


class TestGateMatrix(TestCase):
    def setUp(self):
        self.generator = default_rng(2023)

    def test_same(self):
        for _ in range(100):
            m1 = self.gen_gate_matrix()
            qubits = m1.qubits
            m2 = self.gen_gate_matrix(qubits=qubits)
            product = m1 @ m2
            self.assertTupleEqual(product.qubits, qubits)
            assert_allclose(product.flat_matrix, m1.flat_matrix @ m2.flat_matrix)

    def test_kron(self):
        for _ in range(100):
            m1 = self.gen_gate_matrix()
            qubits1 = m1.qubits
            m2 = self.gen_gate_matrix(qubits=(max(qubits1) + 1,))
            product = m1 @ m2
            self.assertSetEqual(set(product.qubits), set(qubits1) | set(m2.qubits))
            assert_allclose(
                product.sort().flat_matrix,
                kron(m1.sort().flat_matrix, m2.sort().flat_matrix),
            )

    def test_kron_rev(self):
        for _ in range(100):
            m1 = self.gen_gate_matrix()
            qubits1 = m1.qubits
            m2 = self.gen_gate_matrix(qubits=(max(qubits1) + 1,))
            product = m2 @ m1
            self.assertSetEqual(set(product.qubits), set(qubits1 + m2.qubits))
            assert_allclose(
                product.sort().flat_matrix,
                kron(m1.sort().flat_matrix, m2.sort().flat_matrix),
            )

    def test_assoc(self):
        for _ in range(100):
            m1, m2, m3 = (
                self.gen_gate_matrix(),
                self.gen_gate_matrix(),
                self.gen_gate_matrix(),
            )
            self.assertClose(m1 @ m2 @ m3, m1 @ (m2 @ m3))

    def assertClose(self, a: GateMatrix, b: GateMatrix):
        self.assertSetEqual(set(a.qubits), set(b.qubits))
        assert_allclose(a.sort().flat_matrix, b.sort().flat_matrix)

    def gen_gate_matrix(self, num_qubits=None, qubits=None) -> GateMatrix:
        generator = self.generator
        if num_qubits is None:
            if qubits is None:
                num_qubits = generator.integers(1, 2, endpoint=True)
            else:
                num_qubits = len(qubits)
        if qubits is None:
            array = generator.choice(4, replace=False, size=num_qubits)
            assert isinstance(array, ndarray)
            qubits = tuple(array)
        unitary = random_unitary(2**num_qubits, generator)
        return GateMatrix(qubits, unitary.to_matrix().reshape((2,) * (2 * num_qubits)))


if __name__ == "__main__":
    main()
