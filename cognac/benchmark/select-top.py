import shutil

import math
import re
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import CircuitInstruction
from qiskit.quantum_info import hellinger_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveProbabilitiesDict
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.fake_provider import (
    FakeWashingtonV2,
    FakeBrisbane,
    FakeSherbrooke,
)

from compare import cx_count


def main():
    service = QiskitRuntimeService("ibm_cloud")
    max_qubits = 10
    perfect = AerSimulator()
    device_dir = Path("circuits", "ibm_nazca")
    indep_dir = Path("indep")
    original_dir = device_dir / "original"
    select_dir = device_dir / "select"
    select_dir.mkdir(exist_ok=True)
    # brisbane_sim = AerSimulator.from_backend(service.backend("ibm_brisbane"))
    # washington_sim = AerSimulator.from_backend(FakeWashingtonV2())
    # sherbrooke_sim = AerSimulator.from_backend(service.backend("ibm_sherbrooke"))
    nazca_sim = AerSimulator.from_backend(service.backend("ibm_nazca"))
    for benchmark in sorted(original_dir.iterdir()):
        best, best_file = 0, None
        files = []
        for file in benchmark.iterdir():
            (size,) = _pattern.search(file.name).groups()
            n = int(size)
            files.append((n, file))
        files.sort()
        for n, file in files:
            if n > max_qubits or cx_count(file) > max_qubits**2:
                break
            assert n > best
            best, best_file = n, file
        # files.sort(reverse=True)
        # for n, file in files:
        #     if n > best:
        #         continue
        #     circuit = transpile(
        #         QuantumCircuit.from_qasm_file(str(file)),
        #         brisbane_sim,
        #         layout_method="trivial",
        #         routing_method="none",
        #     )
        #     circuit = strip_redundant_measurements(circuit)
        #     perfect_sim = sim_counts(circuit, perfect)
        #     fine = (
        #         hellinger_fidelity(sim_counts(circuit, sherbrooke_sim), perfect_sim)
        #         > 1 / math.e
        #         or hellinger_fidelity(sim_counts(circuit, brisbane_sim), perfect_sim)
        #         > 1 / math.e
        #     )
        #     if fine:
        #         best, best_file = n, file
        #         break
        #     else:
        #         print(f"{file} failed")
        if best_file is None:
            continue
        # original = QuantumCircuit.from_qasm_file(str(best_file))
        # circuit = transpile(original, brisbane_sim)
        # circuit = strip_redundant_measurements(circuit)
        # perfect_sim = sim_counts(circuit, perfect)
        # print(best_file, cx_count(best_file), end=" ")
        # fid1 = hellinger_fidelity(sim_counts(circuit, brisbane_sim), perfect_sim)
        # # fid2 = hellinger_fidelity(sim_counts(original, washington_sim), perfect_sim)
        # print(fid1, end=" ")
        # fid3 = hellinger_fidelity(sim_counts(circuit, sherbrooke_sim), perfect_sim)
        # print(fid3)
        # if fid < 1 / math.e:
        #     break
        print(best_file, cx_count(best_file))
        shutil.copy(best_file, select_dir)


_pattern = re.compile(r"_(\d+)\.qasm")


def sim_counts(circuit: QuantumCircuit, sim: AerSimulator) -> dict:
    # ideal = circuit.remove_final_measurements(False)
    ideal = circuit.copy()
    qubits: dict[int, int] = {}
    for i in circuit:
        if i.operation.name == "measure":
            (q,) = i.qubits
            (c,) = i.clbits
            c_index = int(circuit.find_bit(c).index)
            assert q not in qubits.values()
            # if q not in qubits.values():
            qubits[c_index] = q
    n_qubits = len(qubits)
    assert list(sorted(qubits)) == list(range(n_qubits))
    ordered = list(qubits[q] for q in range(n_qubits))
    ideal.append(SaveProbabilitiesDict(n_qubits), ordered)
    result = sim.run(ideal).result()
    return result.data().get("probabilities_dict")


def strip_redundant_measurements(circuit: QuantumCircuit) -> QuantumCircuit:
    (qubits,) = circuit.qregs
    bits = None
    measured_qubits = set()
    for i in circuit:
        i: CircuitInstruction
        if set(i.qubits) <= measured_qubits:
            continue
        for bit in i.clbits:
            measured_qubits.update(i.qubits)
            ((register, _),) = circuit.find_bit(bit).registers
            if bits is None:
                bits = register
            else:
                assert bits == register
    result = QuantumCircuit(qubits, bits)
    measured_qubits = set()
    for i in circuit:
        if i.operation.name == "measure":
            (q,) = i.qubits
            if q not in measured_qubits:
                result.append(i)
                measured_qubits.add(q)
        else:
            result.append(i)
    return result


if __name__ == "__main__":
    main()
