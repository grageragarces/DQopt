import os
import time
import csv
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_addon_cutting import partition_problem, generate_cutting_experiments, reconstruct_expectation_values
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeKolkataV2 
from qiskit_ibm_runtime import SamplerV2, Batch
from qiskit_aer.primitives import EstimatorV2
from cognac.passmanager import cognac_optimization_stage
from statistics import mean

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

def execute_and_save_data_to_csv(qasm_file,circuit,partitioned,observable,output_csv_path,test_id,num_trials: int = 100,sampler_shots: int = 2**10,
):
    t0 = time.time()
    max_seconds_per_test = 60 
     
    subcircuits = partitioned.subcircuits
    subobservables = partitioned.subobservables

    subexperiments, coefficients = generate_cutting_experiments(
        circuits=subcircuits,
        observables=subobservables,
        num_samples=np.inf
    )

    backend = FakeKolkataV2()
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend)
    isa_subexperiments = {lbl: pm.run(expts) for lbl, expts in subexperiments.items()}

    rec_vals, trial_times = [], []
    for _ in range(num_trials):
        if time.time() - t0 > max_seconds_per_test:
            break
        ts = time.time()
        with Batch(backend=backend) as batch:
            sampler = SamplerV2(mode=batch)
            jobs = {lbl: sampler.run(expts, shots=sampler_shots) for lbl, expts in isa_subexperiments.items()}
        results = {lbl: job.result() for lbl, job in jobs.items()}

        reconstructed_terms = reconstruct_expectation_values(results, coefficients, subobservables)
        rec_val = np.dot(reconstructed_terms, observable.coeffs)
        rec_vals.append(float(np.real(rec_val)))
        trial_times.append(time.time() - ts)

    # exact once (ideal)
    exact_ev = EstimatorV2().run([(circuit, observable)]).result()[0].data.evs
    exact_ev = float(np.real(exact_ev))

    avg_rec = float(np.real(np.round(mean(rec_vals), 8)))
    avg_time = round(mean(trial_times), 3)
    error = float(abs(np.round(avg_rec - exact_ev, 8)))

    subA, subB = subcircuits["A"], subcircuits["B"]
    header = [
        "test_id","qasm_file","time_sec","reconstructed_val","exact_val","error",
        "width_sub_A","width_sub_B","qubits_sub_A","qubits_sub_B","width_orig","qubits_orig"
    ]
    row = [
        test_id, qasm_file, avg_time, avg_rec, float(np.round(exact_ev, 8)), error,
        subA.width(), subB.width(), subA.num_qubits, subB.num_qubits,
        circuit.width(), circuit.num_qubits
    ]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
            f.flush()
        w.writerow(row)

def execute_single_and_save_data_to_csv(qasm_file,circuit,observable,output_csv_path,test_id,num_trials: int = 100,):
    
    t0 = time.time()
    max_seconds_per_test = 60 
    
    backend = FakeKolkataV2()
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend)
    _ = pm.run(circuit)  # parity with cut path

    vals, trial_times = [], []
    for _ in range(num_trials):
        if time.time() - t0 > max_seconds_per_test:
            break
        ts = time.time()
        ev = EstimatorV2().run([(circuit, observable)]).result()[0].data.evs
        vals.append(float(np.real(ev)))
        trial_times.append(time.time() - ts)

    avg_exact = float(np.real(np.round(mean(vals), 8)))
    avg_time = round(mean(trial_times), 3)

    header = [
        "test_id","qasm_file","time_sec","reconstructed_val","exact_val","error",
        "width_sub_A","width_sub_B","qubits_sub_A","qubits_sub_B","width_orig","qubits_orig"
    ]
    row = [
        test_id, qasm_file, avg_time,
        avg_exact,                       # reconstructed_val analogue (no reconstruction)
        avg_exact,                       # exact_val
        0.0,                             # error = 0 by construction
        "", "", "", "",                  # N/A in no-partition
        circuit.width(), circuit.num_qubits
    ]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
            f.flush()
        w.writerow(row)
        
def Main():
    import os
    from qiskit.quantum_info import SparsePauliOp

    # families + range
    stems = [
        "dj_indep_qiskit",
        "grover-v-chain_indep_qiskit",
        "portfoliovqe_indep_qiskit",
        "qaoa_indep_qiskit",
        "qft_indep_qiskit",
        "qwalk-v-chain_indep_qiskit",
    ]
    idxs = range(3, 21)
    base = "./MQT"

    # collect existing files
    files = []
    for s in stems:
        for x in idxs:
            p = os.path.join(base, f"{s}_{x}.qasm")
            if os.path.exists(p):
                files.append(p)

    total = len(files)
    if total == 0:
        print("No .qasm files found in requested set.")
        return

    done = 0
    output_csv_path = "cutting_results.csv"

    for qasm_path in files:
        qasm_file = os.path.basename(qasm_path)

        try:
            # load + set observable width = circuit width
            original_circuit = load_circuit(qasm_path)
            n = original_circuit.num_qubits
            observable = SparsePauliOp(["Z" * n])

            # Test 1: Partition → Optimise → Execute
            partitioned_1 = partition(original_circuit, observable)
            for label in list(partitioned_1.subcircuits.keys()):
                partitioned_1.subcircuits[label] = optimise_with_cognac(partitioned_1.subcircuits[label])
            execute_and_save_data_to_csv(
                qasm_file, original_circuit, partitioned_1, observable, output_csv_path, test_id="1_post_partitioning"
            )

            # Test 2: Optimise → Partition → Execute
            optimised_circuit_2 = optimise_with_cognac(original_circuit)
            partitioned_2 = partition(optimised_circuit_2, observable)
            execute_and_save_data_to_csv(
                qasm_file, optimised_circuit_2, partitioned_2, observable, output_csv_path, test_id="2_pre_partitioning"
            )

            # Test 3: No optimisation
            partitioned_3 = partition(original_circuit, observable)
            execute_and_save_data_to_csv(
                qasm_file, original_circuit, partitioned_3, observable, output_csv_path, test_id="3_no_optimisation"
            )

            # Test 4: No partitioning
            optimised_no_part = optimise_with_cognac(original_circuit)
            execute_single_and_save_data_to_csv(
                qasm_file, optimised_no_part, observable, output_csv_path, test_id="4_no_partitioning"
            )

        except Exception as e:
            # keep going on errors
            print(f"[WARN] {qasm_file}: {e}")

        done += 1
        pct = int(round(100 * done / total))
        print(f"[{done}/{total}] {pct}% — {qasm_file}", flush=True)

if __name__ == "__main__":
    Main()
