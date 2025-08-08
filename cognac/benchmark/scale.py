import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

from experiments.selection import Circuit


def main():
    random.seed(2024)
    directory = Path("lots2wash")
    circuits = list(Circuit.from_path(path) for path in directory.iterdir())
    random.shuffle(circuits)
    circuits.sort(key=Circuit.key)

    groups = list(
        tuple(group) for key, group in groupby(circuits, lambda c: c.benchmarks)
    )
    # for _ in map(process, groups):
    #     pass
    for group in groups:
        process(group)
    # with ProcessPoolExecutor() as pool:
    #     pool.map(process, groups)


reg = re.compile(
    r"(?P<benchmark_identifier>[\w\-]+)_mapped_ibm_washington_qiskit_opt1_(?P<number_of_qubits>\d+)\.qasm"
)


circuit_dir = Path("..", "benchmark", "circuits")


def process(group):
    big_first = sorted(group, key=lambda c: c.qubits, reverse=True)
    for circuit in big_first:
        size = circuit.size()[0]
        if circuit.qubits > 50 or size > 2500:
            continue
        benchmark, params, device, qubits, path = circuit
        name = path.name
        destination = Path("scale")
        print(f"copying {name} to {destination.resolve()}")
        destination.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, destination / name)
        return


if __name__ == "__main__":
    main()
