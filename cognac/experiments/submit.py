import argparse
from itertools import groupby
from pathlib import Path
from random import shuffle
from typing import Optional
from uuid import uuid1

from qiskit import QuantumCircuit, transpile, qasm2
from qiskit_aer.backends.backend_utils import MAX_QUBITS_STATEVECTOR
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.sampler import SamplerV2

from analyze import analyze, save_result
from data import Database
from device import IBMDevice


def main(simulate: bool, classical: int, shots: int, benchmark: Optional[str]):
    print(
        f"Submitting {'simulated' if simulate else 'real'} job for {benchmark}",
        flush=True,
    )
    service = QiskitRuntimeService()

    database = Database(Path("benchmark.db"))
    with database.connect() as cur:
        cur.execute(
            """
            SELECT backend.name FROM backend
            JOIN tket ON backend.id = tket.backend
            JOIN device ON tket.id = device.tket
            JOIN compilation ON device.id = compilation.device
            WHERE classical = ? LIMIT 1
            """,
            [classical],
        )
        (backend,) = cur.fetchone()
    device = IBMDevice.from_name(database, service, backend)
    with database.connect() as cur:
        cur.execute(
            """
            SELECT preprocess.id, preprocess.filename, optimizer.name, compilation.id, compilation.result, preprocess.aq
            FROM benchmark
            JOIN original ON benchmark.id = original.benchmark
            JOIN preprocess ON original.id = preprocess.original
            JOIN compilation ON preprocess.id = compilation.original
            JOIN device ON compilation.device = device.id
            JOIN backend ON device.backend = backend.id AND backend.name = :backend
            JOIN optimizer ON compilation.optimizer = optimizer.id
            LEFT JOIN qiskit_config ON compilation.id = qiskit_config.id
            LEFT JOIN tket_config ON compilation.id = tket_config.id
            LEFT JOIN bqskit_config ON compilation.id = bqskit_config.id
            LEFT JOIN cognac_config ON compilation.id = cognac_config.id
            WHERE classical = :classical AND (
                benchmark.name = :benchmark OR :benchmark IS NULL
            )
            ORDER BY preprocess.id, optimizer.name;
            """,
            dict(backend=backend, classical=classical, benchmark=benchmark),
        )
        results = list(cur.fetchall())
        if simulate:
            results = [x for x in results if x[-1] < 20]

    circuits = []
    for pid, g in groupby(results, key=lambda x: x[0]):
        compilations = list(g)
        original = assert_all_same(x[1] for x in compilations)
        original_circuit = QuantumCircuit.from_qasm_file(
            str(Path("preprocess", original))
        )
        original_circuit.metadata = dict(preprocess=pid)

        circuits.append(original_circuit)

        for _, _, optimizer, cid, result, _ in compilations:
            circuit = QuantumCircuit.from_qasm_file(str(Path("results", result)))
            circuit.metadata = dict(
                preprocess=pid,
                optimizer=optimizer,
                compilation=cid,
                submission=f"{uuid1()}.qasm",
            )
            circuits.append(circuit)

    shuffle(circuits)

    submit = Path("submit")
    submit.mkdir(exist_ok=True)
    transpiled = transpile(
        transpile(circuits, device.qiskit, optimization_level=0),
        device.simulator,
        optimization_level=0,
    )
    for i, circuit in enumerate(transpiled):
        print(circuits[i].count_ops(), circuit.count_ops())
        submission = circuit.metadata.get("submission")
        if submission:
            qasm2.dump(circuit, submit / submission)

    sampler = SamplerV2(mode=device.simulator if simulate else device.qiskit)
    job = sampler.run(transpiled, shots=shots)
    print("Submitted job", job.job_id(), flush=True)
    with database.connect() as cur:
        cur.execute(
            "INSERT INTO job(name, backend, batch) VALUES (?, ?, ?)",
            (job.job_id(), device.bid, len(circuits)),
        )
        job_id = cur.lastrowid
        for i, circuit in enumerate(transpiled):
            cur.execute(
                "INSERT INTO experiment(job, offset, pid, compiled, submitted) VALUES (?, ?, ?, ?, ?)",
                (
                    job_id,
                    i,
                    circuit.metadata["preprocess"],
                    circuit.metadata.get("compilation"),
                    circuit.metadata.get("submission"),
                ),  # TODO organize db better
            )

    if simulate:
        save_result(job.result(), job.job_id(), database)
        analyze(job.job_id(), job.result(), database)


def assert_all_same(iterator):
    try:
        first = next(iterator)
    except StopIteration:
        raise ValueError("Iterator is empty")

    assert all(element == first for element in iterator)

    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit quantum computing jobs.")
    parser.add_argument(
        "mode", choices=["real", "simulate"], help="Mode of the job submission."
    )
    parser.add_argument("classical", type=int, help="Classical parameter for the job.")
    parser.add_argument("shots", type=int, help="Number of shots.")
    parser.add_argument(
        "benchmark", nargs="?", default=None, help="Optional benchmark name."
    )

    args = parser.parse_args()

    main(
        simulate=(args.mode == "simulate"),
        classical=args.classical,
        shots=args.shots,
        benchmark=args.benchmark,
    )
