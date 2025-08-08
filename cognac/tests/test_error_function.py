from unittest import TestCase, main

from numpy import array, pi
from numpy.random import default_rng
from scipy.optimize import check_grad

from cognac.error_function import (
    LinearError,
    SinSquaredError,
    ErrorFunction,
    FidelityFunction,
    CompromiseError,
    ZeroError,
)


class TestErrorFunction(TestCase):
    def setUp(self):
        self.generator = default_rng(2023)

    def test_error(self):
        for _ in range(100):
            error = self.gen_error()
            amp = self.generator.random()
            check = check_grad(lambda a: error(a.flat[0]), lambda a: error.jac(a.flat[0]), array(amp))
            self.assertLess(check, 5e-7)

    def test_fidelity(self):
        for _ in range(100):
            fidelity = self.gen_fidelity()
            theta = self.generator.uniform(-4 * pi, 4 * pi)
            check = check_grad(lambda t: fidelity(t.flat[0]), lambda t: fidelity.derivative(t.flat[0]), array(theta))
            self.assertLess(check, 5e-7)

    def gen_fidelity(self) -> FidelityFunction:
        generator = self.generator
        max_error = generator.random()
        frequency = generator.integers(1, 2, endpoint=True)
        error = self.gen_error()
        return FidelityFunction(max_error, frequency, error)

    def gen_error(self) -> ErrorFunction:
        generator = self.generator
        constructors = [
            ZeroError,
            LinearError,
            SinSquaredError,
            CompromiseError,
        ]
        constructor = constructors[generator.integers(len(constructors))]
        return constructor()


if __name__ == "__main__":
    main()
