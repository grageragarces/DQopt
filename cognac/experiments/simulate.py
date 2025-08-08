import json
import sqlite3
import warnings
from collections import defaultdict
from collections.abc import Generator
from contextlib import closing, contextmanager
from itertools import repeat
from json import JSONEncoder
from pathlib import Path
from random import choice
from sqlite3 import Connection
from time import sleep

from numpy import ndarray, int64
from qiskit import QuantumCircuit, providers
from qiskit.quantum_info import hellinger_fidelity
from qiskit.result import Result
from qiskit_ionq import IonQProvider
from qiskit_ionq.exceptions import IonQJobStateError, IonQJobFailureError
from qiskit_ionq.ionq_backend import IonQBackend

from database import db_connect
from ionq import ionq_translation


class JobStatus:
    PENDING = 0
    RETRIEVED = 1
    FAILED = -1


def main():
    with db_connect() as cur:
        cur.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                status INTEGER NOT NULL DEFAULT 0
            ) STRICT"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS pair (
                ideal INTEGER PRIMARY KEY REFERENCES job,
                noisy INTEGER NOT NULL UNIQUE REFERENCES job
            ) STRICT"""
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS simulations (
                circuit INTEGER PRIMARY KEY REFERENCES circuit,
                jobs INTEGER NOT NULL REFERENCES pair,
                offset INTEGER NOT NULL,
                fidelity REAL CHECK (0 <= fidelity <= 1),
                pass INTEGER AS (fidelity > exp(-1))
            ) STRICT
            """
        )

    # submit()
    # for _ in range(10):
    #     sleep(30)
    #     retrieve()
    #     compare()
    #     submit()
    decide()


def submit():
    filenames = sorted(select_circuits())
    if len(filenames) == 0:
        print("no circuits to simulate")
        return
    else:
        print(f"submitting {len(filenames)} circuits")
    paths = [Path("circuits", filename) for filename in filenames]
    circuits = list(paths_to_circuits(paths))
    translated = ionq_translation().run(circuits)

    backend = get_backend()
    pairs = []
    for circuit in translated:
        ideal = backend.run(circuit).job_id()
        noisy = backend.run(circuit, noise_model="aria-1").job_id()
        pairs.append((ideal, noisy))
    # ideal, noisy = "42", "what"
    with db_connect() as cur:
        ideal_ids = []
        for ideal, noisy in pairs:
            cur.execute("INSERT INTO job(name) VALUES (?) RETURNING *", (ideal,))
            ideal_id = cur.lastrowid
            cur.execute("INSERT INTO job(name) VALUES (?) RETURNING *", (noisy,))
            noisy_id = cur.lastrowid
            cur.execute(
                "INSERT INTO pair(ideal, noisy) VALUES (?, ?)", (ideal_id, noisy_id)
            )
            ideal_ids.append(ideal_id)
        tuples = zip(filenames, ideal_ids, repeat(0))
        cur.executemany(
            """INSERT OR REPLACE INTO simulations(circuit, jobs, offset)
            VALUES ((SELECT id FROM circuits WHERE filename = ?), ?, ?)""",
            tuples,
        )


def select_circuits() -> Generator[str]:
    with db_connect() as cur:
        cur.execute(
            """SELECT filename, benchmark, size, aq, jobs, pass
            FROM circuit LEFT JOIN simulation ON circuit.id = simulation.circuit""",
        )
        result = cur.fetchall()

    # first pass: determine min/max bounds
    max_pass, min_fail = defaultdict(lambda: 0), defaultdict(lambda: 1000)
    for filename, benchmark, size, aq, job, passage in result:
        if passage is None:
            if job is not None:
                min_fail[benchmark] = 0  # TODO avoid magic value
            continue
        if passage:
            if size > max_pass[benchmark]:
                max_pass[benchmark] = size
        else:
            if size < min_fail[benchmark]:
                min_fail[benchmark] = size

    # pass 2: list of candidates
    candidates = defaultdict(list)
    for filename, benchmark, size, aq, job, passage in result:
        if max_pass[benchmark] < size < min_fail[benchmark]:
            candidates[benchmark].append((filename, size, aq))
    for benchmark, l in candidates.items():
        # filename, _, _ = min(l, key=lambda v: (v[2] > 12, abs(v[2] - 12)))
        filename, _, _ = choice(l)
        yield filename


def paths_to_circuits(paths: list[Path]) -> Generator[QuantumCircuit]:
    for path in paths:
        circuit = QuantumCircuit.from_qasm_file(str(path))
        circuit.name = path.stem
        yield circuit


def retrieve():
    with db_connect() as cur:
        cur.execute("SELECT name FROM job WHERE status = ?", (JobStatus.PENDING,))
        jobs = [name for (name,) in cur.fetchall()]
    if len(jobs) == 0:
        print("no jobs to retrieve")
        return
    retrieved, status = [], []
    backend = get_backend()
    for name in jobs:
        try:
            job = backend.retrieve_job(name)
            if job.done():
                retrieved.append(job)
        except IonQJobFailureError as e:
            warnings.warn(f"failed to retrieve {name}: {e}")
            status.append((JobStatus.FAILED, name))
    if len(retrieved) == 0:
        print("no jobs to retrieve")
    else:
        print(f"retrieved {len(retrieved)} jobs")
    for job in retrieved:
        name = job.job_id()
        try:
            result = job.result()
        except ValueError:
            status.append((JobStatus.FAILED, name))
            continue
        filename = f"{name}.json"
        path = Path("simulations", filename)
        path.parent.mkdir(exist_ok=True)
        with open(path, "w") as file:
            json.dump(result.to_dict(), file, cls=NumpyEncoder)
        status.append((JobStatus.RETRIEVED, name))
    with db_connect() as cur:
        cur.executemany("UPDATE job SET status = ? WHERE name = ?", status)


def compare():
    with db_connect() as cur:
        cur.execute(
            """SELECT DISTINCT ideal_job.name, noisy_job.name,
            (ideal_job.status == ? OR noisy_job.status == ?)
            FROM simulation
            JOIN pair ON pair.ideal = simulation.jobs
            JOIN job AS ideal_job ON ideal_job.id = simulation.jobs
            JOIN job AS noisy_job ON noisy_job.id = pair.noisy
            WHERE ideal_job.status != ? AND noisy_job.status != ?
            AND fidelity IS NULL""",
            (JobStatus.FAILED, JobStatus.FAILED, JobStatus.PENDING, JobStatus.PENDING),
        )
        result = cur.fetchall()

    failures = []
    updates = []
    for ideal, noisy, failed in result:
        if failed:
            failures.append((ideal,))
            continue
        ideal_job, noisy_job = stored_job(ideal), stored_job(noisy)
        assert len(ideal_job.results) == len(noisy_job.results)
        for offset in range(len(ideal_job.results)):
            probabilities = ideal_job.results[offset].data.probabilities
            counts = noisy_job.results[offset].data.probabilities
            fidelity = hellinger_fidelity(probabilities, counts)
            updates.append((fidelity, ideal, offset))
    with db_connect() as cur:
        cur.executemany(
            """UPDATE simulation SET fidelity = 0
            WHERE jobs = (SELECT id FROM job WHERE name = ?)""",
            failures,
        )
        cur.executemany(
            """UPDATE simulation SET fidelity = ?
            WHERE jobs = (SELECT id FROM job WHERE name = ?) AND offset = ?""",
            updates,
        )


def stored_job(name: str) -> Result:
    path = job_file(name)
    with open(path, "r") as file:
        return Result.from_dict(json.load(file))


def job_file(name: str) -> Path:
    return Path("simulations", f"{name}.json")


def decide():
    # TODO ensure actually the best
    with db_connect() as cur:
        cur.execute(
            """SELECT filename, benchmark, size, pass, fidelity
            FROM circuit
            LEFT JOIN simulation ON circuit.id = simulation.circuit""",
        )
        result = cur.fetchall()

    benchmarks = defaultdict(list)
    for filename, benchmark, size, passage, fidelity in result:
        if passage is not None:
            benchmarks[benchmark].append((passage, size, filename, fidelity))
    best = []
    for benchmark in sorted(benchmarks):
        passage, size, filename, fidelity = max(benchmarks[benchmark])
        best.append((benchmark, filename))

    with db_connect() as cur:
        cur.execute(
            """CREATE TABLE selected (
            benchmark INTEGER PRIMARY KEY REFERENCES benchmark,
            circuit INTEGER NOT NULL UNIQUE REFERENCES circuit
            ) STRICT"""
        )
        cur.executemany(
            """INSERT INTO selected(benchmark, circuit)
            VALUES(?, (SELECT id FROM circuit WHERE filename = ?))""",
            best,
        )


class NumpyEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, int64):
            return int(obj)
        return super().default(obj)


def get_backend() -> IonQBackend:
    provider = IonQProvider("kbNuQdaBZSzUpVjULSfnqCbVWs6x9yUY")
    return provider.get_backend("simulator", gateset="native")


if __name__ == "__main__":
    main()
