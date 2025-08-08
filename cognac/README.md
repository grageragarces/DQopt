# COGNAC: Circuit Optimization via Gradients and Noise-Aware Compilation

COGNAC is an optimizer for quantum circuits that adapts pulse engineering techniques to a higher level of abstraction.
The code in this repository is experimental and changing significantly, so it is still rather messy and poorly-documented, but the this will hopefully improve once the features stabilize.

You can install COGNAC by cloning the repository and running `pip install .` in the repository root.
You can then use `qiskit.transpile(optimization_method="cognac")`.
See the tests and benchmarks for more detailed examples.

You can run the unit tests by running `tox run` from the repository root, and you can run the benchmark comparisons using the `experiments/benchmark.py` file.
