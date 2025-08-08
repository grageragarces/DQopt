import os
import time
import csv
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_addon_cutting import partition_problem, generate_cutting_experiments, reconstruct_expectation_values
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit_ibm_runtime import SamplerV2, Batch
from qiskit_aer.primitives import EstimatorV2
from cognac.passmanager import cognac_optimization_stage

def load_circuit(qasm_path):
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    qc.remove_final_measurements() # Circuits input to partition_problem should contain no classical registers or bits.
    return qc

def optimise_with_cognac(circuit):
    pm = cognac_optimization_stage()
    return pm.run(circuit)

def partition(circuit, observable):
    n = circuit.num_qubits
    labels = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    partition_labels = "".join(labels)
    return partition_problem(
        circuit=circuit,
        partition_labels=partition_labels,
        observables=observable.paulis
    )

def execute_and_save_data_to_csv(qasm_file, circuit, partitioned, observable, output_csv_path, test_id):
    start = time.time()

    subcircuits = partitioned.subcircuits
    subobservables = partitioned.subobservables
    bases = partitioned.bases

    subexperiments, coefficients = generate_cutting_experiments(
        circuits=subcircuits,
        observables=subobservables,
        num_samples=np.inf
    )

    backend = FakeManilaV2()
    pass_manager = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_subexperiments = {
        lbl: pass_manager.run(expts) for lbl, expts in subexperiments.items()
    }

    with Batch(backend=backend) as batch:
        sampler = SamplerV2(mode=batch)
        jobs = {lbl: sampler.run(expts, shots=2**12) for lbl, expts in isa_subexperiments.items()}
    results = {lbl: job.result() for lbl, job in jobs.items()}

    reconstructed_terms = reconstruct_expectation_values(
        results, coefficients, subobservables
    )

    reconstructed_expval = np.dot(reconstructed_terms, observable.coeffs)

    estimator = EstimatorV2()
    exact_ev = estimator.run([(circuit, observable)]).result()[0].data.evs

    end = time.time()

    subA = subcircuits["A"]
    subB = subcircuits["B"]
    width_A = subA.width()
    width_B = subB.width()
    qubits_A = subA.num_qubits
    qubits_B = subB.num_qubits
    width_orig = circuit.width()
    qubits_orig = circuit.num_qubits
    runtime = end - start
    error = np.real(np.round(reconstructed_expval - exact_ev, 8))

    header = [
        "test_id",
        "qasm_file",
        "time_sec",
        "reconstructed_val",
        "exact_val",
        "error",
        "width_sub_A",
        "width_sub_B",
        "qubits_sub_A",
        "qubits_sub_B",
        "width_orig",
        "qubits_orig"
    ]

    row = [
        test_id,
        qasm_file,
        round(runtime, 3),
        float(np.real(np.round(reconstructed_expval, 8))),
        float(np.round(exact_ev, 8)),
        float(error),
        width_A,
        width_B,
        qubits_A,
        qubits_B,
        width_orig,
        qubits_orig
    ]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)

def Main():
    qasm_path = "./MQT/dj_indep_qiskit_20.qasm"
    qasm_file = os.path.basename(qasm_path)
    output_csv_path = "cutting_results.csv"
    observable = SparsePauliOp(["Z" * 20])  # 20-qubit observable for this circuit

    # Load original circuit
    original_circuit = load_circuit(qasm_path)

    # Test 1: Partition → Optimise → Execute
    partitioned_1 = partition(original_circuit, observable)
    for label in partitioned_1.subcircuits:
        partitioned_1.subcircuits[label] = optimise_with_cognac(partitioned_1.subcircuits[label])
    execute_and_save_data_to_csv(qasm_file, original_circuit, partitioned_1, observable, output_csv_path, test_id="1_post_partitioning")

    # Test 2: Optimise → Partition → Execute
    optimised_circuit_2 = optimise_with_cognac(original_circuit)
    partitioned_2 = partition(optimised_circuit_2, observable)
    execute_and_save_data_to_csv(qasm_file, optimised_circuit_2, partitioned_2, observable, output_csv_path, test_id="2_pre_partitioning")

    # Test 3: No optimisation
    partitioned_3 = partition(original_circuit, observable)
    execute_and_save_data_to_csv(qasm_file, original_circuit, partitioned_3, observable, output_csv_path, test_id="3_no_optimisation")

if __name__ == "__main__":
    Main()
