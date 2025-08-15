from qiskit_ibm_runtime import QiskitRuntimeService
import os, pathlib, shutil

# optional: clear env that could override
os.environ.pop("QISKIT_IBM_RUNTIME_INSTANCE", None)
os.environ.pop("QISKIT_IBM_INSTANCE", None)
os.environ.pop("QISKIT_IBM_CHANNEL", None)
os.environ.pop("QISKIT_IBM_TOKEN", None)

# nuke previously saved account (in case it points to IBM Cloud/CRN)
try:
    QiskitRuntimeService.delete_account()
except Exception:
    pass

import time
import csv
import numpy as np
from statistics import mean

from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.quantum_info import SparsePauliOp

from qiskit_addon_cutting import (
    partition_problem,
    generate_cutting_experiments,
    reconstruct_expectation_values,
)
from qiskit_ibm_runtime import SamplerV2, Batch, Batch
from qiskit_aer.primitives import EstimatorV2


# ---------- FILL THESE ----------
IBM_QUANTUM_TOKEN = "xxx"           
IBM_INSTANCE = "xxx"        
BACKEND_NAME = "ibm_brisbane"  #torino is also an option     
# -----------------------------------

# ---- LIMITS ----
NUM_SAMPLES = 8         # Monte Carlo samples for cutting (small = faster)
SAMPLER_SHOTS = 100      # shots per sub-experiment
TRIALS = 1               # repeats per test
PER_TEST_SOFT_CAP = 0  # only start a test if at least this many seconds remain
RUN_TESTS = {"3"} #{"1", "2", "4"}
# ----------------------------


# --- optional optimizer (silent no-op if missing) ---
def optimise_with_cognac(circ):
    try:
        from cognac.passmanager import cognac_optimization_stage
        pm = cognac_optimization_stage()
        return pm.run(circ)
    except Exception:
        return circ
# ----------------------------------------------------
    
def get_service_and_backend():
    # Build a service that *ignores* any saved CRN account.
    token = os.getenv("IBM_QUANTUM_TOKEN") or "<YOUR_IBM_QUANTUM_TOKEN>"
    if not token:
        raise RuntimeError("Set IBM_QUANTUM_TOKEN or hardcode your token in get_service_and_backend().")

    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        instance=IBM_INSTANCE,
        token=token,
    )
    backend = service.backend(BACKEND_NAME) if BACKEND_NAME else service.least_busy(simulator=False)
    return service, backend

def load_circuit_from_qasm(qasm_path):
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    qc.remove_final_measurements()
    return qc


def partition(circuit, observable):
    n = circuit.num_qubits
    labels = ["A"] * (n // 2) + ["B"] * (n - n // 2)
    return partition_problem(
        circuit=circuit,
        partition_labels="".join(labels),
        observables=observable.paulis,
    )


def execute_and_save_data_to_csv(
    qasm_file, circuit, partitioned, observable, output_csv_path, test_id,
    num_trials: int = TRIALS, sampler_shots: int = SAMPLER_SHOTS, num_samples: int = NUM_SAMPLES,
):
    subcircuits = partitioned.subcircuits
    subobservables = partitioned.subobservables

    subexperiments, coefficients = generate_cutting_experiments(
        circuits=subcircuits, observables=subobservables, num_samples=num_samples
    )

    service, backend = get_service_and_backend()

    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_subexperiments = {lbl: pm.run(expts) for lbl, expts in subexperiments.items()}

    rec_vals, trial_times = [], []
    try:
        for _ in range(num_trials):
            t_submit = time.time()

            with Batch(backend=backend) as batch:
                sampler = SamplerV2(mode=batch)
                jobs = {lbl: sampler.run(expts, shots=sampler_shots)
                        for lbl, expts in isa_subexperiments.items()}

            results = {lbl: job.result(timeout=100) for lbl, job in jobs.items()}
            reconstructed_terms = reconstruct_expectation_values(
                results, coefficients, subobservables
            )
            rec_val = np.dot(reconstructed_terms, observable.coeffs)
            rec_vals.append(float(np.real(rec_val)))
            trial_times.append(time.time() - t_submit)

    except Exception as e:
        print(f"[WARN runtime execute {test_id}] {e}")
        rec_vals.append(float("nan"))
        trial_times.append(float("nan"))

    try:
        with Batch(backend=backend) as batch:
            estimator = EstimatorV2(mode=batch)
            exact_ev = estimator.run([(circuit, observable)]).result(timeout=20)[0].data.evs
        exact_ev = float(np.real(exact_ev))
    except Exception:
        exact_ev = float("nan")

    def _mean_clean(xs):
        xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
        return mean(xs) if xs else float("nan")

    avg_rec = float(np.real(np.round(_mean_clean(rec_vals), 8)))
    avg_time = round(_mean_clean(trial_times), 3)
    error = float(abs(np.round(avg_rec - exact_ev, 8))) \
        if not (np.isnan(avg_rec) or np.isnan(exact_ev)) else float("nan")

    subA, subB = subcircuits["A"], subcircuits["B"]
    header = ["test_id","qasm_file","time_sec","reconstructed_val","exact_val","error",
              "width_sub_A","width_sub_B","qubits_sub_A","qubits_sub_B","width_orig","qubits_orig"]
    row = [test_id, qasm_file, avg_time, avg_rec,
           float(np.round(exact_ev, 8)) if not np.isnan(exact_ev) else exact_ev,
           error, subA.width(), subB.width(), subA.num_qubits, subB.num_qubits,
           circuit.width(), circuit.num_qubits]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header); f.flush()
        w.writerow(row)

def execute_and_save_data_to_csv(
    qasm_file, circuit, partitioned, observable, output_csv_path, test_id,
    num_trials: int = TRIALS, sampler_shots: int = SAMPLER_SHOTS, num_samples: int = NUM_SAMPLES,
):
    subcircuits = partitioned.subcircuits
    subobservables = partitioned.subobservables

    subexperiments, coefficients = generate_cutting_experiments(
        circuits=subcircuits, observables=subobservables, num_samples=num_samples
    )

    service, backend = get_service_and_backend()

    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_subexperiments = {lbl: pm.run(expts) for lbl, expts in subexperiments.items()}

    rec_vals, trial_times = [], []
    try:
        for _ in range(num_trials):
            t_submit = time.time()

            with Batch(backend=backend) as batch:
                sampler = SamplerV2(mode=batch)
                jobs = {lbl: sampler.run(expts, shots=sampler_shots)
                        for lbl, expts in isa_subexperiments.items()}

            results = {lbl: job.result(timeout=100) for lbl, job in jobs.items()}
            reconstructed_terms = reconstruct_expectation_values(
                results, coefficients, subobservables
            )
            rec_val = np.dot(reconstructed_terms, observable.coeffs)
            rec_vals.append(float(np.real(rec_val)))
            trial_times.append(time.time() - t_submit)

    except Exception as e:
        print(f"[WARN runtime execute {test_id}] {e}")
        rec_vals.append(float("nan"))
        trial_times.append(float("nan"))

    try:
        with Batch(backend=backend) as batch:
            estimator = EstimatorV2(mode=batch)
            exact_ev = estimator.run([(circuit, observable)]).result(timeout=20)[0].data.evs
        exact_ev = float(np.real(exact_ev))
    except Exception:
        exact_ev = float("nan")

    def _mean_clean(xs):
        xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
        return mean(xs) if xs else float("nan")

    avg_rec = float(np.real(np.round(_mean_clean(rec_vals), 8)))
    avg_time = round(_mean_clean(trial_times), 3)
    error = float(abs(np.round(avg_rec - exact_ev, 8))) \
        if not (np.isnan(avg_rec) or np.isnan(exact_ev)) else float("nan")

    subA, subB = subcircuits["A"], subcircuits["B"]
    header = ["test_id","qasm_file","time_sec","reconstructed_val","exact_val","error",
              "width_sub_A","width_sub_B","qubits_sub_A","qubits_sub_B","width_orig","qubits_orig"]
    row = [test_id, qasm_file, avg_time, avg_rec,
           float(np.round(exact_ev, 8)) if not np.isnan(exact_ev) else exact_ev,
           error, subA.width(), subB.width(), subA.num_qubits, subB.num_qubits,
           circuit.width(), circuit.num_qubits]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header); f.flush()
        w.writerow(row)

def execute_single_and_save_data_to_csv(
    qasm_file,
    circuit,
    observable,
    output_csv_path,
    test_id,
    num_trials: int = TRIALS,
    sampler_shots: int = SAMPLER_SHOTS,  # kept for parity w/ other paths
):

    service, backend = get_service_and_backend()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_circuit = pm.run(circuit)

    vals, trial_times = [], []
    try:
        for _ in range(num_trials):
            t_submit = time.time()

            # Batch on the real backend (aligned with multi-subcircuit path)
            with Batch(backend=backend) as batch:
                estimator = EstimatorV2(mode=batch)
                estimator.options.default_shots = sampler_shots  # applies to subsequent .run()
                job = estimator.run([(isa_circuit, observable)])
            
            try:
                ev = job.result()[0].data.evs
                vals.append(float(np.real(ev)))
            except Exception:
                vals.append(float("nan"))

            trial_times.append(time.time() - t_submit)

    except Exception as e:
        print(f"[WARN runtime execute {test_id}] {e}")
        vals.append(float("nan"))
        trial_times.append(float("nan"))

    # clean mean (identical helper as your other path)
    def _mean_clean(xs):
        xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
        return mean(xs) if xs else float("nan")

    avg_exact = float(np.real(np.round(_mean_clean(vals), 8)))
    avg_time = round(_mean_clean(trial_times), 3)

    # CSV schema kept identical to cut path for downstream union
    header = [
        "test_id","qasm_file","time_sec","reconstructed_val","exact_val","error",
        "width_sub_A","width_sub_B","qubits_sub_A","qubits_sub_B","width_orig","qubits_orig"
    ]
    row = [
        test_id,
        qasm_file,
        avg_time,
        float("nan"),                 # reconstructed_val (N/A for single)
        avg_exact,                    # exact_val := Estimator on real backend
        float("nan"),                 # error (no reference vs reconstructed)
        float("nan"), float("nan"),   # no subcircuits
        float("nan"), float("nan"),
        circuit.width(),
        circuit.num_qubits,
    ]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header); f.flush()
        w.writerow(row)

def iter_existing_qasm_files():

    stems = [
        "dj_indep_qiskit",
        # "grover-v-chain_indep_qiskit",
        # "portfoliovqe_indep_qiskit",
        # "qaoa_indep_qiskit",
        "qft_indep_qiskit",
        # "qwalk-v-chain_indep_qiskit",
    ]
    idxs = range(10, 86, 15)  # 10, 20, ..., 100
    base = "./MQT"
    for s in stems:
        for x in idxs:
            p = os.path.join(base, f"{s}_{x}.qasm")
            if os.path.exists(p):
                yield p

def drop_classical(circ: QuantumCircuit) -> QuantumCircuit:
    """Return a copy of `circ` with:
       - all measurements removed
       - all classical conditions cleared
       - no classical regs/bits"""
    qc = QuantumCircuit(circ.num_qubits, name=circ.name)
    qc.global_phase = circ.global_phase
    qc.metadata = getattr(circ, "metadata", None)

    for inst, qargs, cargs in circ.data:
        if inst.name == "measure":
            continue  # kill measures
        # clone + clear classical condition if any
        inst2 = inst.copy()
        if hasattr(inst2, "condition") and inst2.condition is not None:
            inst2.condition = None
        qc.append(inst2, qargs)

    # ensure no classical regs/bits
    qc._cregs = []
    qc._clbits = []
    return qc

def Main():
    output_csv_path = "cutting_results_ibm_open_tests12.csv"

    files = list(iter_existing_qasm_files())
    if not files:
        print("No .qasm files found. Nothing to run.")
        return

    service, backend = get_service_and_backend()
    print(f"Using backend: {backend.name}")
    total = len(files)

    for i, qasm_path in enumerate(files, 1):
        qasm_file = os.path.basename(qasm_path)
        try:
            original_circuit = drop_classical(load_circuit_from_qasm(qasm_path))
        except Exception as e:
            print(f"[SKIP load] {qasm_file}: {e}")
            continue

        n = original_circuit.num_qubits
        observable = SparsePauliOp(["Z" * n])

        # Test 1: Partition → Optimise (per subcircuit) → Execute
        if "1" in RUN_TESTS:
            ran_any = True
            try:
                partitioned_1 = partition(original_circuit, observable)
                # optimise each subcircuit independently
                for lbl in list(partitioned_1.subcircuits.keys()):
                    partitioned_1.subcircuits[lbl] = optimise_with_cognac(
                        partitioned_1.subcircuits[lbl]
                    )
                execute_and_save_data_to_csv(
                    qasm_file, original_circuit, partitioned_1, observable,
                    output_csv_path, test_id="1_post_partitioning",
                    num_trials=TRIALS, sampler_shots=SAMPLER_SHOTS, num_samples=NUM_SAMPLES
                )
            except Exception as e:
                print(f"[WARN test 1] {qasm_file}: {e}")

        # Test 2: Optimise (whole circuit) → Partition → Execute
        if "2" in RUN_TESTS:
            ran_any = True
            try:
                optimised_2 = optimise_with_cognac(original_circuit)
                partitioned_2 = partition(optimised_2, observable)
                execute_and_save_data_to_csv(
                    qasm_file, optimised_2, partitioned_2, observable,
                    output_csv_path, test_id="2_pre_partitioning",
                    num_trials=TRIALS, sampler_shots=SAMPLER_SHOTS, num_samples=NUM_SAMPLES
                )
            except Exception as e:
                print(f"[WARN test 2] {qasm_file}: {e}")

        print(f"[{i}/{total}] {int(round(100 * i / total))}% — {qasm_file}", flush=True)
        
        # Test 3: Only Pre-Opt → Execute (no partition/cutting)
        if "3" in RUN_TESTS:
            ran_any = True
            try:
                optimised_3 = optimise_with_cognac(original_circuit)
                execute_single_and_save_data_to_csv(
                    qasm_file, optimised_3, observable, output_csv_path,
                    test_id="3_only_preopt", num_trials=TRIALS
                )
            except Exception as e:
                print(f"[WARN test 3] {qasm_file}: {e}")

        # Test 4: Only Distribution (Partition → Execute, no optimisation)
        if "4" in RUN_TESTS:
            ran_any = True
            try:
                partitioned_4 = partition(original_circuit, observable)
                # NO optimisation here
                execute_and_save_data_to_csv(
                    qasm_file, original_circuit, partitioned_4, observable,
                    output_csv_path, test_id="4_only_distribution",
                    num_trials=TRIALS, sampler_shots=SAMPLER_SHOTS, num_samples=NUM_SAMPLES
                )
            except Exception as e:
                print(f"[WARN test 4] {qasm_file}: {e}")
                
if __name__ == "__main__":
    Main()
