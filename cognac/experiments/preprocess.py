import itertools
import math
import random
import re
from collections import Counter
from pathlib import Path
from sqlite3 import Cursor
from uuid import uuid1

from qiskit import QuantumCircuit, transpile, qasm2
from qiskit.circuit import Qubit
from qiskit.quantum_info import hellinger_fidelity
from qiskit.transpiler import PassManagerConfig, TranspilerError
from qiskit.transpiler.preset_passmanagers.builtin_plugins import (
    DefaultLayoutPassManager,
)
from qiskit_aer import AerSimulator
from qiskit_aer.backends.backend_utils import MAX_QUBITS_STATEVECTOR
from qiskit_aer.library import save_probabilities_dict
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, RuntimeJobV2

from config import Config, BenchmarkConfig
from data import Abstraction, Database
from device import IBMDevice


# MAX_QUBITS_STATEVECTOR = 26


def main():
    service = QiskitRuntimeService()
    config = Config.from_file(Path("config.yaml"))
    database = Database(Path("benchmark.db"))
    setup(config.benchmarks, database)
    backend_name = config.backend
    print(f"preprocessing circuits for {backend_name}", flush=True)
    device = IBMDevice.from_name(database, service, backend_name)

    while True:
        filenames = list(select(config, database, device))
        preprocess(device, filenames, database)

        if not filenames:
            return


def setup(config: BenchmarkConfig, database: Database):
    with database.connect() as cur:
        files = list(Path("circuits").iterdir())
        random.shuffle(files)

        for file in files:
            filename = file.name
            benchmark, a, size = _pattern.fullmatch(filename).groups()
            if benchmark not in config:
                continue
            if a == "indep_tket":
                abstraction = Abstraction.INDEP
            elif a == "mapped_ionq_aria1_tket_graph":
                abstraction = Abstraction.MAPPED
            else:
                raise ValueError(a)
            cur.execute("SELECT id FROM benchmark WHERE name = ?", [benchmark])
            bid_result = cur.fetchone()
            if bid_result:
                (bid,) = bid_result
            else:
                cur.execute("INSERT INTO benchmark(name) VALUES (?)", [benchmark])
                bid = cur.lastrowid
            cur.execute(
                """
                INSERT INTO original (filename, benchmark, abstraction, size) VALUES (
                    ?,
                    ?,
                    (SELECT id FROM abstraction WHERE name = ?),
                    ?
                )
                """,
                (filename, bid, abstraction, int(size)),
            )


def select(config: Config, database: Database, dev: IBMDevice):
    with database.connect() as cur:
        cur.execute(
            """
            SELECT benchmark.name, original.size, original.filename,
                   preprocess.size, preprocess.filename, pass
            FROM benchmark
            JOIN original ON benchmark.id = original.benchmark
            JOIN abstraction ON abstraction.id = original.abstraction
            LEFT JOIN preprocess ON preprocess.original = original.id AND preprocess.device = ?
            LEFT JOIN simulate ON preprocess.id = simulate.circuit
            WHERE abstraction.name = ?
            ORDER BY benchmark, original.size;
            """,
            (dev.did, Abstraction.INDEP),
        )
        for b, bg in itertools.groupby(cur.fetchall(), key=lambda x: x[0]):
            for size, g in itertools.groupby(bg, key=lambda x: x[1]):
                rows = list(g)
                for _, _, filename, prep, _, _ in rows:
                    if prep is None and b in config.benchmarks:
                        yield filename
                if any(not p for _, _, _, _, _, p in rows):
                    break
                if any(ps > MAX_QUBITS_STATEVECTOR for _, _, _, ps, _, _ in rows):
                    break


def select_smallest(
    cur: Cursor, indep: int, device: IBMDevice, benchmarks: dict[int, int]
):
    for b, min_size in benchmarks.items():
        cur.execute(
            """
                SELECT original.filename FROM original
                LEFT JOIN preprocess ON original.id = preprocess.original AND device = ?
                WHERE abstraction = ? AND benchmark = ?
                AND original.size = ? AND preprocess.size IS NULL
            """,
            (device.did, indep, b, min_size),
        )
        for (filename,) in cur.fetchall():
            yield filename


def preprocess(device: IBMDevice, filenames: list[str], database: Database):
    directory = Path("circuits")
    process_dir = Path("preprocess")
    process_dir.mkdir(exist_ok=True)
    circuits = [
        (filename, QuantumCircuit.from_qasm_file(str(directory / filename)))
        for filename in filenames
    ]

    target = device.qiskit.target
    config = PassManagerConfig(target=target)
    layout = DefaultLayoutPassManager().pass_manager(config, 3)
    for filename, circuit in circuits:
        circuit.name = filename
        print(f"compiling {filename}", flush=True)
        size0, count0, aq0 = preprocess_metrics(circuit)
        laid_out = layout.run(circuit)
        size1, count1, aq1 = preprocess_metrics(laid_out)
        assert size0 == size1
        translated = transpile(laid_out, device.qiskit)
        size2, count2, aq2 = preprocess_metrics(translated)
        assert size2 < size1 * 2
        transpiled = layout.run(translated)
        size, count, aq = preprocess_metrics(transpiled)
        assert size2 == size
        validate(transpiled, device)
        uid = str(uuid1())
        new_filename = f"{uid}.qasm"
        transpiled.name = uid
        transpiled.metadata["filename"] = new_filename
        qasm2.dump(transpiled, process_dir / new_filename)
        with database.connect() as cur:
            cur.execute(
                """
                INSERT INTO preprocess(filename, original, device, size, count, aq)
                VALUES (?, (SELECT id FROM original WHERE filename = ?), ?, ?, ?, ?)
                """,
                (new_filename, filename, device.did, size, count, aq),
            )

        if size <= MAX_QUBITS_STATEVECTOR:
            simulate_circuit(transpiled, circuit, device, database)


def validate(circuit: QuantumCircuit, device: IBMDevice):
    for instruction in circuit:
        if instruction.name == "barrier":
            continue
        q = instruction.qubits
        assert len(q) <= 2, instruction.name
        err = device.qiskit.target[instruction.name][
            qubit_indices(circuit, instruction.qubits)
        ].error
        if err >= 0.5:
            raise TranspilerError(
                f"{circuit.name} uses op {instruction.name} on qubits {instruction.qubits} with error {err}"
            )


def preprocess_metrics(circuit: QuantumCircuit) -> tuple[int, int, int]:
    qubits, count = set(), 0
    for insn in circuit:
        if insn.name == "barrier":
            continue
        q = insn.qubits
        qubits.update(q)
        if len(q) == 2:
            count += 1
    size = len(qubits)
    aq = max(size, math.ceil(math.sqrt(count)))
    return size, count, aq


def qubit_indices(
    circuit: QuantumCircuit, qubits: tuple[Qubit, ...]
) -> tuple[int, ...]:
    return tuple(circuit.find_bit(q).index for q in qubits)


def simulate_circuit(
    circuit: QuantumCircuit,
    original: QuantumCircuit,
    device: IBMDevice,
    database: Database,
):
    ideal = AerSimulator()
    original = transpile(original, ideal)
    n_bits = save_probabilities(original)
    print(f"Simulating original circuit: {original.name}", flush=True)
    ideal_results = Counter(
        ideal.run(original, shots=1)
        .result()
        .results[0]
        .data.probabilities.binary_probabilities(n_bits)
    )

    print(f"Simulating noisy circuit: {circuit.name}", flush=True)
    stripped = strip_extra_measurements(circuit)
    if original.name.split("_")[0] in {"ghz", "dj", "wstate"}:
        method = "matrix_product_state"
    else:
        method = "automatic"
    simulator = device.simulator
    original_method = simulator.options.method
    simulator.options.method = method
    try:
        sampler = SamplerV2(mode=simulator)
        experimental = get_counts(sampler.run([stripped], shots=100))
        fidelity = hellinger_fidelity(ideal_results, experimental)
        if 0.2 < fidelity < 0.5:
            experimental += get_counts(sampler.run([stripped]))
            fidelity = hellinger_fidelity(ideal_results, experimental)
    finally:
        simulator.options.method = original_method
    passed = fidelity > 1 / math.e
    print(f"Fidelity", fidelity, passed)
    if fidelity < 0.1 and ideal_results.keys() != experimental.keys():
        print("Keys", ideal_results.keys(), experimental.keys())
    with database.connect() as cur:
        cur.execute(
            """
            INSERT INTO simulate(circuit, fidelity, pass) VALUES (
                (SELECT id FROM preprocess WHERE filename = ?),
                ?,
                ?
            )
            """,
            (circuit.metadata["filename"], fidelity, passed),
        )


def get_counts(job: RuntimeJobV2):
    return Counter(next(iter(next(iter(job.result())).data.values())).get_counts())


def strip_extra_measurements(circuit: QuantumCircuit) -> QuantumCircuit:
    result = circuit.copy_empty_like()
    qubits, c_bits = set(), set()
    for i in circuit:
        if i.name == "measure":
            if any(q in qubits for q in i.qubits):
                continue
            qubits.update(i.qubits)
            if any(c in c_bits for c in i.clbits):
                continue
            c_bits.update(i.clbits)
        result.append(i)
    registers = set(
        assert_only(circuit.find_bit(c).registers)[0] for c in c_bits | qubits
    )
    if set(result.cregs) | set(result.qregs) != registers:
        updated = QuantumCircuit(*registers)
        for ci in result:
            updated.append(ci)
        return updated
    return result


def assert_only(l: list):
    (result,) = l
    return result


_pattern = re.compile(
    r"^([a-z-0-9]+)_(?:[a-z-0-9]+_)*(mapped_ionq_aria1_tket_graph|indep_tket)_(\d+)\.qasm$"
)


def save_probabilities(circuit: QuantumCircuit) -> int:
    mapping = {}
    for i in circuit:
        if i.name == "measure":
            qubits = i.qubits
            c_bits = i.clbits
            assert len(qubits) == len(c_bits)
            for q, c in zip(qubits, c_bits):
                assert c not in mapping
                # TODO consider duplicate qubit arguments
                if q not in mapping.values():
                    mapping[c] = q
    assert set(mapping) <= set(circuit.clbits), (mapping, circuit.clbits)
    qubits = [mapping[c] for c in circuit.clbits if c in mapping]
    circuit.remove_final_measurements()
    save_probabilities_dict(circuit, qubits)
    return len(qubits)


if __name__ == "__main__":
    main()
