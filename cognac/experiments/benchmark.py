import random
from argparse import ArgumentParser
from dataclasses import dataclass
from math import pi
from pathlib import Path
from sqlite3 import Cursor
from typing import Optional

from numpy.random import Generator
from qiskit import QuantumCircuit
from qiskit.circuit import Qubit
from qiskit.transpiler import TranspilerError
from qiskit_ibm_runtime import QiskitRuntimeService

from config import Config
from data import Database
from device import ClassicalDevice
from device import IBMDevice
from optimizers import CognacOptimizer, init_cognac
from preprocess import qubit_indices


def main(circuit: Optional[Path] = None, validate: bool = False):

    config = Config.from_file(Path("config.yaml"))
    database = Database(Path("benchmark.db"))
    service = QiskitRuntimeService()
    device = IBMDevice.from_name(database, service, config.backend)
    classical_device = ClassicalDevice.current()
    with database.connect() as cur:
        if circuit:
            circuits = [circuit]
        else:
            circuits = select_circuits(cur, config)
        print(f"Optimizing {len(circuits)} circuits", flush=True)
        classical_id = classical_device.save(cur)

    if validate:
        for circuit in circuits:
            validate_circuit(circuit, device)
        print("Validation successful")

    optimizers = list(config.optimizers)
    if any(isinstance(optimizer, CognacOptimizer) for optimizer in optimizers):
        init_cognac(device)

    for i, circuit in enumerate(circuits):
        print(f"Optimizing circuit {i}", flush=True)
        random.shuffle(optimizers)
        for optimizer in optimizers:
            print(f"Optimizer: {optimizer}", flush=True)
            result, time = optimizer.optimize(circuit, device)
            validate_transpilation(circuit, result)
            count, weighted = circuit_stats(result)
            with database.connect() as cur:
                cur.execute(
                    """
                    INSERT INTO compilation(optimizer, classical, device, original, result, time, count, weighted) 
                    VALUES (
                        (SELECT id FROM optimizer WHERE name = ?),
                        ?,
                        ?,
                        (SELECT id FROM preprocess WHERE filename = ?),
                        ?, ?, ?, ?
                    )
                    """,
                    (
                        str(optimizer),
                        classical_id,
                        device.did,
                        circuit.name,
                        result.name,
                        time,
                        count,
                        weighted,
                    ),
                )

                optimizer.save_settings(cur, cur.lastrowid)


def select_circuits(cur: Cursor, config: Config) -> list[Path]:
    did = setup(cur, config)
    query = """
    SELECT b.name, p.filename
    FROM preprocess p
    JOIN original o ON p.original = o.id
    JOIN benchmark b ON o.benchmark = b.id
    JOIN simulate s ON p.id = s.circuit AND s.pass
    JOIN (
        SELECT original.benchmark, MAX(original.size) AS max_size
        FROM original
        JOIN preprocess ON preprocess.original = original.id AND device = :did
        JOIN simulate ON preprocess.id = simulate.circuit AND pass
        GROUP BY original.benchmark
    ) max_sizes ON o.benchmark = max_sizes.benchmark AND o.size = max_sizes.max_size
    WHERE o.size >= :min_size AND p.device = :did
    ORDER BY p.count, p.aq, o.size, p.size, random()
    """
    if config.benchmarks.random:
        query = query.replace("ORDER BY", "ORDER BY random(),")
    cur.execute(query, dict(did=did, min_size=config.benchmarks.min_size))
    return [
        Path("preprocess", filename)
        for b, filename in cur.fetchall()
        if b in config.benchmarks
    ]


def setup(cur: Cursor, config: Config) -> tuple[int, int]:
    cur.executemany(
        "INSERT INTO optimizer(name) VALUES (?)",
        [[str(optimizer)] for optimizer in config.optimizers],
    )
    cur.execute(
        """
        SELECT device.id FROM device
        JOIN backend ON backend.id = device.backend AND backend.name = ?
        JOIN preprocess ON preprocess.device = device.id
        JOIN simulate ON preprocess.id = simulate.circuit
        ORDER BY time DESC LIMIT 1
        """,
        [config.backend],
    )
    try:
        (noise,) = cur.fetchone()
    except TypeError:
        raise LookupError(config)
    return noise


def seed_transpiler(random: Generator) -> int:
    return int(random.integers(2**32))


def validate_circuit(file: Path, dev: IBMDevice) -> None:
    c = QuantumCircuit.from_qasm_file(str(file))
    target = dev.qiskit.target
    for o in c:
        name = o.name
        if name == "barrier":
            continue
        err = target[o.name][qubit_indices(c, o.qubits)].error
        if err >= 0.5:
            raise TranspilerError(
                f"{file} uses op {o.name} on qubits {o.qubits} with error {err}"
            )


def validate_transpilation(original: Path, optimized: Path):
    original_circuit = QuantumCircuit.from_qasm_file(str(original))
    optimized_circuit = QuantumCircuit.from_qasm_file(str(optimized))
    original_qubits, optimized_qubits = set(), set()
    for o in original_circuit:
        original_qubits.update(qubit_indices(original_circuit, o.qubits))
    for o in optimized_circuit:
        optimized_qubits.update(qubit_indices(optimized_circuit, o.qubits))
    if original_qubits == optimized_qubits:
        print("Qubits match")
    else:
        print(f"Qubits do not match: {original_qubits} != {optimized_qubits}")


@dataclass(frozen=True)
class Result:
    size: int
    depth: int
    time: float


def circuit_stats(result: Path) -> tuple[int, float]:
    compiled = QuantumCircuit.from_qasm_file(str(result))
    count: dict = compiled.count_ops()
    gates = (
        count.get("rxx", 0)
        + count.get("rzz", 0)
        + count.get("cx", 0)
        + count.get("cz", 0)
        + count.get("ecr", 0)
    )
    weighted = _weighted(compiled)
    return gates, weighted


def _weighted(circuit: QuantumCircuit) -> float:
    result = (
        len(circuit.get_instructions("cx"))
        + len(circuit.get_instructions("cz"))
        + len(circuit.get_instructions("ecr"))
    )
    durations = []
    for ci in list(circuit.get_instructions("rzz")) + list(
        circuit.get_instructions("rxx")
    ):
        op = ci.operation
        (theta,) = op.params
        duration = abs(((theta + pi / 2) % pi) * 2 / pi - 1)
        result += duration
        durations.append(duration)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description="Optimize quantum circuits.")
    parser.add_argument(
        "circuit", nargs="?", type=str, default=None, help="Path to the circuit file"
    )
    parser.add_argument("--validate", action="store_true", help="Validate the circuit")
    args = parser.parse_args()
    main(Path(args.circuit) if args.circuit else None, args.validate)
