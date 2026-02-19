"""
analyse_distribution.py
========================
Compares two distribution strategies across all QASM circuits in ./MQT:

  LOCAL  — Partition first → then optimise each sub-circuit independently
  GLOBAL — Optimise the whole circuit first → then partition

For every (circuit, num_QPUs) pair the script records:
  • total communication cost   (cross-partition 2-qubit gates = telegate/teledata ops)
  • 2-qubit gate count per partition
  • average 2-qubit gates across partitions
  • wall-clock time for the whole process

QPUs tested: 2 … min(10, n_qubits)   — each QPU is assigned ≥1 qubit (tight allocation)
Network topology: fully interconnected (any QPU can communicate with any other)

Output: results.csv
"""

import os
import re
import csv
import time
import math
import string
import traceback
from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

# qiskit-addon-cutting ≥ 0.9
from qiskit_addon_cutting import partition_problem

# ── optional cognac optimiser (silent no-op if unavailable) ──────────────────
def optimise(circ: QuantumCircuit) -> QuantumCircuit:
    """Run cognac circuit optimisation; fall back to identity if not available."""
    try:
        from cognac.passmanager import cognac_optimization_stage  # type: ignore
        pm = cognac_optimization_stage()
        return pm.run(circ)
    except Exception:
        return circ
# ─────────────────────────────────────────────────────────────────────────────

MQT_DIR   = "./MQT"
OUTPUT_CSV = "results.csv"
MAX_QPUS  = 10
PARTITION_LABELS = string.ascii_uppercase  # A B C … Z (we'll never exceed 10)


# ── Helpers ───────────────────────────────────────────────────────────────────

def drop_classical(circ: QuantumCircuit) -> QuantumCircuit:
    """Strip measurements, conditions, and classical bits from a circuit."""
    qc = QuantumCircuit(circ.num_qubits, name=circ.name)
    qc.global_phase = circ.global_phase
    idx_of = {q: circ.find_bit(q).index for q in circ.qubits}
    for instr in circ.data:
        op   = instr.operation
        qids = [idx_of[q] for q in instr.qubits]
        qnew = [qc.qubits[i] for i in qids]
        if op.name == "measure":
            continue
        op2 = op.copy()
        if hasattr(op2, "condition") and op2.condition is not None:
            op2.condition = None
        qc.append(op2, qnew)
    qc._cregs  = []
    qc._clbits = []
    return qc


def load_circuit(path: str) -> QuantumCircuit:
    qc = QuantumCircuit.from_qasm_file(path)
    return drop_classical(qc)


def iter_qasm_files(folder: str):
    """Yield (path, algorithm_name, n_qubits) for every .qasm file in folder."""
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".qasm"):
            continue
        path = os.path.join(folder, fname)
        stem = fname[:-5]  # strip .qasm
        # Algorithm name = everything before the trailing _<digits>
        m = re.match(r"^(.+?)_(\d+)$", stem)
        if m:
            alg_name = m.group(1)
            n_qubits  = int(m.group(2))
        else:
            alg_name = stem
            n_qubits  = None          # will be filled from the circuit
        yield path, alg_name, n_qubits


def make_partition_labels(n_qubits: int, k: int) -> str:
    """
    Distribute n_qubits across k partitions as evenly as possible.
    Returns a string of length n_qubits, e.g. 'AABBBC' for n=6, k=3.
    Qubits are allocated sequentially: first base=n//k qubits per partition,
    with the first (n % k) partitions receiving one extra qubit.
    """
    base, extra = divmod(n_qubits, k)
    labels = []
    for p in range(k):
        size = base + (1 if p < extra else 0)
        labels.extend([PARTITION_LABELS[p]] * size)
    return "".join(labels)


def count_cross_partition_2q(circ: QuantumCircuit, partition_map: str) -> int:
    """
    Count 2-qubit gates in `circ` whose two qubits belong to different partitions.
    This equals the number of telegate/teledata operations required.
    """
    count = 0
    for instr in circ.data:
        if len(instr.qubits) == 2:
            q0 = circ.find_bit(instr.qubits[0]).index
            q1 = circ.find_bit(instr.qubits[1]).index
            if partition_map[q0] != partition_map[q1]:
                count += 1
    return count


def count_2q_per_subcircuit(subcircuits: dict) -> dict:
    """
    Count 2-qubit gates inside each sub-circuit returned by partition_problem.
    QPD marker operations (qpd_1q / qpd_2q) are excluded — they are artefacts
    of the cutting decomposition, not genuine local 2-qubit interactions.
    """
    result = {}
    for label, sc in subcircuits.items():
        count = sum(
            1
            for instr in sc.data
            if len(instr.qubits) == 2
            and "qpd" not in instr.operation.name
        )
        result[label] = count
    return result


def do_partition(circ: QuantumCircuit, k: int) -> tuple:
    """
    Partition `circ` into k sub-circuits using qiskit-addon-cutting.
    Returns (subcircuits_dict, partition_label_string) or raises on failure.
    """
    n = circ.num_qubits
    labels_str = make_partition_labels(n, k)
    obs = SparsePauliOp(["Z" * n])
    pp = partition_problem(
        circuit=circ,
        partition_labels=labels_str,
        observables=obs.paulis,
    )
    return pp.subcircuits, labels_str


# ── Core analysis ─────────────────────────────────────────────────────────────

def analyse_circuit(circ: QuantumCircuit, k: int, method: str) -> dict:
    """
    Run one (circuit, k, method) experiment.

    method == 'local'  → partition first, then optimise each sub-circuit
    method == 'global' → optimise whole circuit first, then partition

    Returns a dict of result fields.
    """
    t_start = time.perf_counter()

    if method == "local":
        # 1. Partition the original circuit
        subcircuits, labels_str = do_partition(circ, k)
        # 2. Optimise each sub-circuit independently
        subcircuits = {lbl: optimise(sc) for lbl, sc in subcircuits.items()}
        # Communication cost is measured on the ORIGINAL circuit before opt
        comm_cost = count_cross_partition_2q(circ, labels_str)

    elif method == "global":
        # 1. Optimise the whole circuit
        opt_circ = optimise(circ)
        # 2. Partition the optimised circuit
        subcircuits, labels_str = do_partition(opt_circ, k)
        # Communication cost is measured on the OPTIMISED circuit
        comm_cost = count_cross_partition_2q(opt_circ, labels_str)

    else:
        raise ValueError(f"Unknown method: {method}")

    elapsed = time.perf_counter() - t_start

    # Per-partition 2Q gate counts (QPD markers excluded)
    per_part = count_2q_per_subcircuit(subcircuits)

    # Number of non-empty partitions actually produced
    n_partitions = len(subcircuits)

    two_q_counts = [per_part.get(PARTITION_LABELS[p], 0) for p in range(n_partitions)]
    avg_2q = sum(two_q_counts) / n_partitions if n_partitions else float("nan")

    return {
        "n_partitions": n_partitions,
        "comm_cost": comm_cost,
        "avg_2q_per_partition": round(avg_2q, 4),
        "per_partition_2q": per_part,   # dict keyed by partition label
        "time_sec": round(elapsed, 4),
    }


# ── CSV writer ────────────────────────────────────────────────────────────────

def build_header(max_partitions: int) -> list:
    base = [
        "algorithm_name",
        "num_qubits",
        "original_2q_gate_count",
        "method",
        "num_qpus_tested",
        "num_partitions",
        "total_comm_cost",
        "avg_2q_gates_per_partition",
    ]
    partition_cols = [f"2q_gates_partition_{PARTITION_LABELS[i]}" for i in range(max_partitions)]
    base += partition_cols + ["time_sec"]
    return base


def build_row(
    alg_name, n_qubits, orig_2q, method, k, result, header
) -> list:
    per_part = result["per_partition_2q"]
    row = {
        "algorithm_name":             alg_name,
        "num_qubits":                 n_qubits,
        "original_2q_gate_count":     orig_2q,
        "method":                     method,
        "num_qpus_tested":            k,
        "num_partitions":             result["n_partitions"],
        "total_comm_cost":            result["comm_cost"],
        "avg_2q_gates_per_partition": result["avg_2q_per_partition"],
        "time_sec":                   result["time_sec"],
    }
    # Fill per-partition columns
    for col in header:
        if col.startswith("2q_gates_partition_"):
            lbl = col[-1]  # single letter
            row[col] = per_part.get(lbl, "")  # empty = NaN in the CSV
    return [row.get(h, "") for h in header]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not os.path.isdir(MQT_DIR):
        print(f"[ERROR] MQT directory not found: {MQT_DIR}")
        return

    qasm_files = list(iter_qasm_files(MQT_DIR))
    if not qasm_files:
        print(f"[ERROR] No .qasm files found in {MQT_DIR}")
        return

    total_files = len(qasm_files)
    print(f"Found {total_files} QASM file(s) in {MQT_DIR}\n")

    header      = build_header(MAX_QPUS)
    rows        = []
    suite_start = time.perf_counter()
    file_times  = []  # wall time per completed file, used for rolling ETA

    def fmt_seconds(s: float) -> str:
        s = int(s)
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h:
            return f"{h}h {m}m {sec}s"
        if m:
            return f"{m}m {sec}s"
        return f"{sec}s"

    def print_progress(files_done: int) -> None:
        pct       = 100.0 * files_done / total_files
        elapsed   = time.perf_counter() - suite_start
        avg_file  = sum(file_times) / len(file_times) if file_times else None
        eta_str   = fmt_seconds(avg_file * (total_files - files_done)) if avg_file else "?"
        bar_width = 32
        filled    = int(bar_width * files_done / total_files)
        bar       = "#" * filled + "-" * (bar_width - filled)
        print(
            f"\n  Progress: [{bar}] {pct:5.1f}%"
            f"  |  {files_done}/{total_files} files"
            f"  |  elapsed {fmt_seconds(elapsed)}"
            f"  |  ETA {eta_str}\n",
            flush=True,
        )

    for file_idx, (path, alg_name, n_qubits_fname) in enumerate(qasm_files, start=1):
        fname      = os.path.basename(path)
        file_start = time.perf_counter()
        print(f"[{file_idx}/{total_files}] Loading  {fname} ...", end=" ", flush=True)

        try:
            circ = load_circuit(path)
        except Exception as e:
            print(f"[SKIP -- load error] {e}")
            file_times.append(time.perf_counter() - file_start)
            print_progress(file_idx)
            continue

        n = circ.num_qubits
        if n_qubits_fname is not None and n_qubits_fname != n:
            print(
                f"[WARN] filename says {n_qubits_fname} qubits but circuit has {n} -- "
                f"using circuit value"
            )
        n_qubits = n

        # Original 2-qubit gate count -- before any optimisation or partitioning
        orig_2q = sum(
            1 for instr in circ.data
            if len(instr.qubits) == 2 and instr.operation.name != "barrier"
        )

        # QPU range: 2 ... min(MAX_QPUS, n)  (each QPU must hold >= 1 qubit)
        max_k = min(MAX_QPUS, n_qubits)
        if max_k < 2:
            print(f"[SKIP -- only {n_qubits} qubit(s), need >= 2 for distribution]")
            file_times.append(time.perf_counter() - file_start)
            print_progress(file_idx)
            continue

        print(f"{n_qubits}q -- testing k = 2...{max_k}")

        for k in range(2, max_k + 1):
            for method in ("local", "global"):
                try:
                    result = analyse_circuit(circ, k, method)
                    row = build_row(alg_name, n_qubits, orig_2q, method, k, result, header)
                    rows.append(row)
                    print(
                        f"  k={k:2d}  {method:6s}  "
                        f"comm={result['comm_cost']:4d}  "
                        f"avg2q={result['avg_2q_per_partition']:.2f}  "
                        f"t={result['time_sec']:.3f}s"
                    )
                except Exception as e:
                    print(f"  [WARN] k={k} method={method}: {e}")
                    traceback.print_exc()

        file_times.append(time.perf_counter() - file_start)
        print_progress(file_idx)

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    total_elapsed = time.perf_counter() - suite_start
    print(f"Done -- {len(rows)} rows written to {OUTPUT_CSV}  (total time: {fmt_seconds(total_elapsed)})")


if __name__ == "__main__":
    main()