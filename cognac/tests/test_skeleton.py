from math import pi
from unittest import TestCase, main

from numpy import ndindex, array
from numpy.random import default_rng
from scipy.optimize import check_grad

from cognac.error_function import FidelityFunction
from cognac.skeleton import Axis, PulseGate, Skeleton
from test_error_function import TestErrorFunction
from test_gate_matrix import TestGateMatrix


class TestSkeleton(TestCase):
    def setUp(self):
        self.generator = default_rng(2023)
        self.error_test = TestErrorFunction()
        self.error_test.setUp()
        self.matrix_test = TestGateMatrix()
        self.matrix_test.setUp()

    def test_gate(self):
        for _ in range(100):
            gate = self.gen_gate()
            theta = self.generator.uniform(0, 2 * pi)
            for i in ndindex(gate.pulse.cos_matrix.shape):
                check = check_grad(
                    lambda t: gate(t.flat[0]).matrix[i].imag,
                    lambda t: gate.jac(t.flat[0]).matrix[i].imag,
                    array(theta),
                )
                self.assertLess(check, 5e-7)

    def test_skeleton(self):
        for _ in range(100):
            skeleton = self.gen_skeleton()
            params = self.generator.uniform(0.1, pi / 4 - 0.1, size=len(skeleton.gates))
            check = check_grad(skeleton, skeleton.jac, params)
            self.assertLess(check, 5e-7)

    def gen_skeleton(self, num_qubits=None, num_gates=None) -> Skeleton:
        generator = self.generator
        if num_qubits is None:
            num_qubits = generator.integers(2, 3, endpoint=True)
        if num_gates is None:
            num_gates = generator.integers(2, 5, endpoint=True)
        gates = [self.gen_gate(num_qubits) for _ in range(num_gates)]
        target = self.matrix_test.gen_gate_matrix(qubits=tuple(range(num_qubits)))
        return Skeleton(gates, target)

    def gen_gate(self, num_qubits=None, axis=None) -> PulseGate:
        generator = self.generator
        if num_qubits is None:
            num_qubits = generator.integers(2, 3, endpoint=True)

        if axis is None:
            axes = list(Axis)
            axis = axes[generator.integers(len(axes))]
        qubits = tuple(generator.choice(num_qubits, replace=False, size=axis.dim))
        # error = SinSquaredError()
        error = self.error_test.gen_error()
        fidelity = FidelityFunction(0.1, 1, error)
        return PulseGate(axis, qubits, fidelity)


if __name__ == "__main__":
    main()
