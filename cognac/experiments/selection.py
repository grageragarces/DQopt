import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from qiskit import QuantumCircuit


@dataclass(frozen=True)
class Circuit:
    benchmark: str
    device: str
    qubits: int
    path: Path

    @classmethod
    def from_path(cls, path: Path):
        filename = path.name
        pattern = r"^([\w\-]+)_mapped_(\w+)_\w+_\w+_(\d+)\.qasm$"

        match = re.match(pattern, filename)

        if not match:
            raise ValueError(path.name)
        benchmark, device, qubits = match.groups()
        return cls(benchmark, device, int(qubits), path)

    def size(self):
        qiskit = QuantumCircuit.from_qasm_file(str(self.path))
        size2, size1, size0 = 0, 0, 0
        for gate, count in qiskit.count_ops().items():
            if gate in {"rxx", "rzz", "cx", "cz", "cp", "ecr"}:
                size2 += count
            elif gate in {"r", "rx", "ry", "x", "sx"}:
                size1 += count
            elif gate == "rz":
                size0 += count
            elif gate in {"measure", "barrier"}:
                continue
            else:
                raise ValueError(gate)
        return size2, size1, size0, self.path.stat().st_size, len(self.path.name)

    def key(self) -> tuple[str, str, int]:
        return self.benchmark, self.device, self.qubits


def main():
    random.seed(2024)
    directory = Path("bulk")
    circuits = list(
        Circuit.from_path(path) for path in directory.iterdir() if predicate(path.name)
    )
    random.shuffle(circuits)
    circuits.sort(key=Circuit.key)

    groups = list(tuple(group) for key, group in groupby(circuits, Circuit.key))
    sample = random.sample(groups, 12)
    with ProcessPoolExecutor() as pool:
        pool.map(process, sample)


benchmarks = Path("benchmarks")


def process(group):
    best: Circuit = min(group, key=Circuit.size)
    path = best.path
    name = path.name
    print(f"copying {name}")
    shutil.copyfile(path, benchmarks.joinpath(name))


def predicate(name: str) -> bool:
    return "_ibm_montreal_" in name
    # return (
    #     name.startswith("qft") or name.startswith("qpe") or name.startswith("shor")
    # ) and "_ibm_washington_" in name


if __name__ == "__main__":
    main()
