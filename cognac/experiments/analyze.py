import json
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import Optional, Iterable

from qiskit import QuantumCircuit, transpile
from qiskit.primitives import PrimitiveResult, PubResult
from qiskit.quantum_info import hellinger_fidelity
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import (
    QiskitRuntimeService,
    RuntimeDecoder,
    RuntimeJobFailureError,
    RuntimeInvalidStateError,
    RuntimeEncoder,
    RuntimeJobTimeoutError,
)

from data import Database, JobStatus
from preprocess import save_probabilities


def main(job_id: str):
    database = Database(Path("benchmark.db"))
    result = retrieve_job(job_id, database)
    if result:
        analyze(job_id, result, database)


def retrieve_job(job_id: str, database: Database) -> Optional[PrimitiveResult]:
    with database.connect() as cur:
        cur.execute(
            """
            SELECT job.id, status.name, data FROM job
            JOIN status ON status.id = job.status
            LEFT JOIN result ON result.id = job.id WHERE job.name = ?
            """,
            [job_id],
        )
        # TODO make job_id naming less confusing
        jid, state, filename = cur.fetchone()
    status = JobStatus(state)
    if status == JobStatus.FAILURE:
        return None
    if filename is not None:
        file = Path("data", filename)
        assert file.exists()
        with open(file) as f:
            return json.load(f, cls=RuntimeDecoder)
    print("Retrieving job from backend", flush=True)
    service = QiskitRuntimeService()
    job = service.job(job_id)
    match job.status():
        case "INITIALIZING" | "QUEUED":
            print("Job is still pending")
            return None
        case "CANCELLED" | "ERROR":
            print("Job is cancelled")
            mark_failure(job_id, database)
            return None
        case "RUNNING" | "DONE":
            try:
                result = job.result(timeout=300)
            except RuntimeJobTimeoutError:
                print("Job timed out")
                return None
            except (RuntimeJobFailureError, RuntimeInvalidStateError):
                print("Job failed")
                mark_failure(job_id, database)
                return None
        case _:
            raise RuntimeError(f"Unknown job status {job.status()}")
    save_result(result, job_id, database)
    return result


def save_result(result, job_id, database):
    file = Path("data", f"{job_id}.json")
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w") as f:
        json.dump(result, f, cls=RuntimeEncoder)
    with database.connect() as cur:
        cur.execute(
            """
            INSERT INTO result(id, data) VALUES ((SELECT id FROM job WHERE name = ?), ?)
            """,
            [job_id, file.name],
        )
        cur.execute(
            """
            UPDATE job
            SET status = (SELECT id FROM status WHERE name = ?) WHERE name = ?
            """,
            (JobStatus.SUCCESS, job_id),
        )
    return result


def mark_failure(job_id: str, database: Database):
    with database.connect() as cur:
        cur.execute(
            """
            UPDATE job
            SET status = (SELECT id FROM status WHERE name = ?) WHERE name = ?
            """,
            (JobStatus.FAILURE, job_id),
        )


def analyze(job_id: str, results: PrimitiveResult, database: Database):
    results: Iterable[PubResult]
    result_list = list(results)
    result_list.sort(key=result_pid)
    for pid, g in groupby(result_list, result_pid):
        print(f"Preprocess {pid}")
        with database.connect() as cur:
            cur.execute(
                """
                SELECT benchmark.name, original.filename FROM preprocess
                JOIN original ON preprocess.original = original.id
                JOIN benchmark ON original.benchmark = benchmark.id
                WHERE preprocess.id = ?
                """,
                [pid],
            )
            benchmark, filename = cur.fetchone()
        print(f"Benchmark {benchmark} from {filename}")
        sim = AerSimulator()
        original = transpile(
            QuantumCircuit.from_qasm_file(str(Path("circuits", filename))),
            sim,
            optimization_level=3,
        )
        n_bits = save_probabilities(original)
        probabilities = Counter(
            sim.run(original)
            .result()
            .results[0]
            .data.probabilities.binary_probabilities(n_bits)
        )
        for result in g:
            meta = result.metadata["circuit_metadata"]
            optimizer = meta.get("optimizer")
            cid = int(meta["compilation"]) if "compilation" in meta else None
            if optimizer == "cognac":
                with database.connect() as cur:
                    cur.execute("SELECT window FROM cognac_config WHERE id = ?", [cid])
                    (window,) = cur.fetchone()
                optimizer = f"cognac{window}"
            # TODO this should be unnecessary if the preprocessing strips out the extra register
            counts = Counter(list(result.data.values())[-1].get_counts())
            fidelity = hellinger_fidelity(probabilities, counts)
            print(optimizer, fidelity, flush=True)
            if fidelity < 0.01:
                print(
                    f"Very low fidelity; top counts: {counts.most_common(3)} but expected {probabilities.most_common(3)}"
                )
            with database.connect() as cur:
                cur.execute(
                    """
                    INSERT INTO analysis(id, fidelity)
                    VALUES (
                        (SELECT experiment.id FROM experiment
                         JOIN job ON experiment.job = job.id
                         AND job.name = :job_id AND pid = :pid
                         AND compiled IS :cid),
                        :fidelity)
                    ON CONFLICT DO NOTHING
                    """,
                    dict(job_id=job_id, pid=pid, cid=cid, fidelity=fidelity),
                )


def result_pid(r: PubResult) -> int:
    return int(r.metadata["circuit_metadata"]["preprocess"])


if __name__ == "__main__":
    main(sys.argv[1])
