# Delete: #CHANGE
from qiskit_ibm_runtime import QiskitRuntimeService
import os, pathlib, shutil
from qiskit_ibm_runtime import QiskitRuntimeService
import os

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
import math

from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.quantum_info import SparsePauliOp, PauliList

from qiskit_addon_cutting import (
    partition_problem,
    generate_cutting_experiments,
    reconstruct_expectation_values,
)
from qiskit_ibm_runtime import SamplerV2, Batch, EstimatorV2
# from qiskit_aer.primitives import EstimatorV2
from qiskit import transpile

# ========================================
# ⚡ URGENT: MODIFIED FOR 10-MIN RUN ⚡
# ========================================
NUM_SAMPLES = 4 #CHANGE #8
SAMPLER_SHOTS = 100      # shots per sub-experiment
TRIALS = 2               # repeats per test
PER_TEST_SOFT_CAP = 0    # only start a test if at least this many seconds remain
RUN_TESTS = {"1", "2", "4"}   # ONLY pre/post partitioning (skip baselines 3,4)
# ========================================


# --- optional optimizer (silent no-op if missing) ---
def optimise_with_cognac(circ):
    try:
        from cognac.passmanager import cognac_optimization_stage
        pm = cognac_optimization_stage()
        return pm.run(circ)
    except Exception:
        return circ
# ----------------------------------------------------
    
# def get_service_and_backend():
#     # Build a service that *ignores* any saved CRN account.
#     token = os.getenv("IBM_QUANTUM_TOKEN") or "<YOUR_IBM_QUANTUM_TOKEN>"
#     if not token:
#         raise RuntimeError("Set IBM_QUANTUM_TOKEN or hardcode your token in get_service_and_backend().")

#     service = QiskitRuntimeService(
#         channel="ibm_quantum_platform",
#         instance=IBM_INSTANCE,
#         token=token,
#     )
#     backend = service.backend(BACKEND_NAME) if BACKEND_NAME else service.least_busy(simulator=False)
#     return service, backend

def get_service_and_backend():
    token = os.getenv("QISKIT_IBM_TOKEN") or "<IBM_CLOUD_API_KEY>"
    if not token:
        raise RuntimeError("Set QISKIT_IBM_TOKEN (IBM Cloud API key).")

    instance = os.getenv("QISKIT_IBM_INSTANCE") or "<CRN-or-instance-name>"

    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token="BYaJfaQMl3gsJe9gvLTd0mHBQPzTvKz7oQoZZ1zERcib" ,
        instance="crn:v1:bluemix:public:quantum-computing:us-east:a/4346284dc2594124bf0bbcf48403a2ae:0b351bdb-bd54-45ee-9543-df7f46b075af::" 
    )
    backend = service.backend(os.getenv("BACKEND_NAME") or "ibm_torino")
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
    
def _mean_clean(xs): 
    xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))] 
    return mean(xs) if xs else float("nan")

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

    avg_rec = float(np.real(np.round(_mean_clean(rec_vals), 8)))
    avg_time = round(_mean_clean(trial_times), 3)
    error = float(abs(np.round(avg_rec - exact_ev, 8))) \
        if not (np.isnan(avg_rec) or np.isnan(exact_ev)) else float("nan")

    subA, subB = subcircuits["A"], subcircuits["B"]
    
    # Extract circuit type from filename (e.g., "qaoa", "dj", "qft")
    circuit_type = qasm_file.split("_")[0] if "_" in qasm_file else ""
    
    header = ["origin", "strategy", "communication_noise_multiplier", "local_noise", 
              "communication_primitive", "num_qubits", "circuit_depth", "partitioned_depth",
              "num_partitions_requested", "num_partitions_tested", "noise_free_expectation",
              "noisy_expectation", "zne_expectation", "noisy_error", "zne_error",
              "error_reduction", "partition_time", "shots", "seed"]
    
    row = [
        test_id,                    # origin
        qasm_file,                  # strategy
        avg_time,                   # communication_noise_multiplier (partition time)
        avg_rec,                    # local_noise (reconstructed value)
        "",                         # communication_primitive (empty)
        "",                         # num_qubits (empty for now)
        float(subA.width()),        # circuit_depth
        float(subB.width()),        # partitioned_depth
        float(subA.num_qubits),     # num_partitions_requested
        float(subB.num_qubits),     # num_partitions_tested
        circuit.width(),            # noise_free_expectation
        circuit.num_qubits,         # noisy_expectation
        circuit_type,               # zne_expectation (circuit type)
        float(circuit.num_qubits),  # noisy_error
        test_id,                    # zne_error
        float(np.round(exact_ev, 8)) if not np.isnan(exact_ev) else exact_ev,  # error_reduction
        error,                      # partition_time
        SAMPLER_SHOTS,              # shots
        ""                          # seed (empty)
    ]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header); f.flush()
        w.writerow(row)

def normalize_observable(observable, n_qubits: int) -> SparsePauliOp:
    # Case 1: Already SparsePauliOp
    if isinstance(observable, SparsePauliOp):
        k = observable.num_qubits
        if k == n_qubits:
            return observable.simplify()
        if k > n_qubits:
            raise ValueError(f"Observable ({k}q) > circuit ({n_qubits}q).")
        # pad with I's to match circuit width
        pad = "I" * (n_qubits - k)
        paulis = PauliList([p.to_label() + pad for p in observable.paulis])
        return SparsePauliOp(paulis, coeffs=np.real(observable.coeffs)).simplify()

    # Case 2: Plain Pauli string ("ZZI")
    if isinstance(observable, str):
        if set(observable) - set("IXYZ"):
            raise ValueError(f"Invalid Pauli string: {observable}")
        if len(observable) < n_qubits:
            observable = observable + "I" * (n_qubits - len(observable))
        elif len(observable) > n_qubits:
            raise ValueError(f"Observable ({len(observable)}q) > circuit ({n_qubits}q).")
        return SparsePauliOp.from_list([(observable, 1.0)]).simplify()

    # Case 3: PauliList → promote to SparsePauliOp, pad if needed
    if isinstance(observable, PauliList):
        if observable.num_qubits != n_qubits:
            pad = "I" * (n_qubits - observable.num_qubits)
            labels = [p.to_label() + pad for p in observable]
        else:
            labels = [p.to_label() for p in observable]
        return SparsePauliOp.from_list([(lbl, 1.0) for lbl in labels]).simplify()

    raise TypeError(f"Observable must be SparsePauliOp, str, or PauliList, got {type(observable)}")

def execute_single_and_save_data_to_csv(
    qasm_file,
    circuit: QuantumCircuit,
    observable: SparsePauliOp,
    output_csv_path: str,
    test_id: str,
    num_trials: int = TRIALS,
    sampler_shots: int = SAMPLER_SHOTS,
):
    """
    Test 3/4: run circuit *without* cutting, measuring expectation value via Sampler.
    """
    service, backend = get_service_and_backend()

    # Transpile / ISA
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_circuit = pm.run(circuit)

    obs = normalize_observable(observable, circuit.num_qubits)

    # We do num_trials repeats to average runtime variability.
    vals, trial_times = [], []
    try:
        for _ in range(num_trials):
            t0 = time.time()
            with Batch(backend=backend) as batch:
                sampler = SamplerV2(mode=batch)
                # Single job: list with one (circuit, observable) pair
                job = sampler.run([(isa_circuit, obs)], shots=sampler_shots)
            ev = job.result(timeout=500)[0].data.evs  # scalar expectation value
            vals.append(float(np.real(ev)))
            trial_times.append(time.time() - t0)
    except Exception as e:
        print(f"[WARN runtime execute {test_id}] {e}")
        # Still produce a CSV row
        vals.append(float("nan"))
        trial_times.append(float("nan"))

    # --- 5) Run Estimator on hardware as a reference on the *same* ISA objects ---
    # Using Runtime Estimator avoids densification paths in Aer for larger n.
    try:
        with Batch(backend=backend) as batch:
            estimator = EstimatorV2(mode=batch)
            exact_ev = estimator.run([(isa_circuit, obs)]).result(timeout=500)[0].data.evs
        exact_ev = float(np.real(exact_ev))
    except Exception as e:
        print(f"[WARN runtime estimator {test_id}] {e}")
        exact_ev = float("nan")

    # --- 6) Helpers to average while ignoring NaNs (identical semantics to your cut path) ---
    avg_rec  = float(np.round(_mean_clean(vals), 8))     # reconstructed_val := Sampler avg
    avg_time = round(_mean_clean(trial_times), 3)
    err = abs(avg_rec - exact_ev) if not (math.isnan(avg_rec) or math.isnan(exact_ev)) else float("nan")

    # Extract circuit type from filename
    circuit_type = qasm_file.split("_")[0] if "_" in qasm_file else ""
    
    # --- 7) Write one CSV row (keep schema identical to cut path) ---
    header = [
        "origin", "strategy", "communication_noise_multiplier", "local_noise", 
        "communication_primitive", "num_qubits", "circuit_depth", "partitioned_depth",
        "num_partitions_requested", "num_partitions_tested", "noise_free_expectation",
        "noisy_expectation", "zne_expectation", "noisy_error", "zne_error",
        "error_reduction", "partition_time", "shots", "seed"
    ]
    row = [
        test_id,                                 # origin
        qasm_file,                               # strategy
        avg_time,                                # communication_noise_multiplier
        avg_rec,                                 # local_noise (Sampler avg on transpiled circuit)
        "",                                      # communication_primitive (empty)
        "",                                      # num_qubits (empty)
        float("nan"),                            # circuit_depth (N/A - no partition)
        float("nan"),                            # partitioned_depth (N/A - no partition)
        float("nan"),                            # num_partitions_requested (N/A - no partition)
        float("nan"),                            # num_partitions_tested (N/A - no partition)
        circuit.width(),                         # noise_free_expectation (original logical width)
        circuit.num_qubits,                      # noisy_expectation (original logical qubits)
        circuit_type,                            # zne_expectation (circuit type)
        float(circuit.num_qubits),               # noisy_error
        test_id,                                 # zne_error
        float(np.round(exact_ev, 8)) if not math.isnan(exact_ev) else exact_ev,  # error_reduction
        err,                                     # partition_time
        SAMPLER_SHOTS,                           # shots
        ""                                       # seed (empty)
    ]

    file_exists = os.path.exists(output_csv_path)
    with open(output_csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header); f.flush()
        w.writerow(row); f.flush()
    print(f"[CSV] wrote row for {qasm_file} (test={test_id}) → {output_csv_path}")


# ========================================
# ⚡ URGENT: MODIFIED FOR MISSING RANGES ⚡
# ========================================
def iter_existing_qasm_files():
    """
    MODIFIED: Only test DJ and QFT with missing qubit ranges.
    
    Missing bins that need data:
    - 31-35 (need at least one qubit in this range)
    - 41-45
    - 46-50
    - 56-60
    - 61-65
    - 71-75
    - 76-80
    """
    stems = [
        "dj_indep_qiskit",      # UNCOMMENTED - has missing data
        "qft_indep_qiskit",     # UNCOMMENTED - has missing data
    ]
    
    # ========================================
    # CHOOSE YOUR STRATEGY (uncomment ONE):
    # ========================================
    
    idxs = [35, 43, 45, 48, 50, 58, 60, 63, 65, 72, 75, 77, 80]
    
    # ========================================
    
    base = "./MQT"
    for s in stems:
        for x in idxs:
            p = os.path.join(base, f"{s}_{x}.qasm")
            if os.path.exists(p):
                yield p
# ========================================


def _iter_ops(circ):
    for instr in circ.data:
        yield instr.operation, instr.qubits, instr.clbits

def drop_classical(circ: QuantumCircuit) -> QuantumCircuit:
    """Return a copy of `circ` with:
       - all measurements removed
       - all classical conditions cleared
       - no classical regs/bits
       - qubits reindexed so ops don't reference original registers
    """
    qc = QuantumCircuit(circ.num_qubits, name=circ.name)
    qc.global_phase = circ.global_phase
    qc.metadata = getattr(circ, "metadata", None)

    # Map original qubits -> integer indices once
    # (works even if circ has multiple named QuantumRegisters, e.g. 'coin', 'pos')
    idx_of = {q: circ.find_bit(q).index for q in circ.qubits}

    for instr in circ.data:
        op   = instr.operation
        qids = [idx_of[q] for q in instr.qubits]          # indices in old circuit
        qnew = [qc.qubits[i] for i in qids]               # remap to new circuit

        if op.name == "measure":
            continue  # drop measurements entirely

        op2 = op.copy()
        # clear any classical condition
        if hasattr(op2, "condition") and op2.condition is not None:
            op2.condition = None

        qc.append(op2, qnew)  # no clbits at all

    # ensure no classical regs/bits
    qc._cregs = []
    qc._clbits = []
    return qc

def Main():
    output_csv_path = "cutting_results_all.csv"

    files = list(iter_existing_qasm_files())
    if not files:
        print("No .qasm files found. Nothing to run.")
        return

    service, backend = get_service_and_backend()
    print(f"Using backend: {backend.name}")
    print(f"⚡ URGENT MODE: Testing {len(files)} circuits to fill missing ranges")
    print(f"⚡ NUM_SAMPLES={NUM_SAMPLES}, RUN_TESTS={RUN_TESTS}")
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
    
    print("\n" + "="*80)
    print("⚡ URGENT RUN COMPLETE!")
    print(f"Results saved to: {output_csv_path}")
    print("Next step: python merge_results.py")
    print("="*80)
                
if __name__ == "__main__":
    Main()