"""
analyse_distribution.py
========================
GLOBAL strategy across all QASM circuits in ./MQT:

  GLOBAL — Optimise full circuit first → partition the optimised circuit →
            strip QPD markers → count 2Q gates per sub-circuit (after distribution)

For every (circuit, num_QPUs) pair the script records:
  • total communication cost   (cross-partition 2-qubit gates on the optimised circuit)
  • 2-qubit gate count per partition  (counted from each sub-circuit AFTER partitioning)
  • average 2-qubit gates across partitions
  • wall-clock time for the (k, method) task

QPUs tested: 2 … min(10, n_qubits)   — each QPU is assigned ≥1 qubit (tight allocation)
Network topology: fully interconnected (any QPU can communicate with any other)

Parallelism: NUM_WORKERS processes (default 10), one file per worker at a time.

Output: results_global.csv  (written row-by-row as results arrive)
"""

import os
import re
import csv
import time
import string
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_addon_cutting import partition_problem 
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.primitives import BackendSamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
 
backend = FakeBrisbane()
# ── Config ────────────────────────────────────────────────────────────────────
MQT_DIR          = "./MQT"
OUTPUT_CSV       = "results_global.csv"
MAX_QPUS         = 10
NUM_WORKERS      = 10
PARTITION_LABELS = string.ascii_uppercase   # A B C … Z
# ─────────────────────────────────────────────────────────────────────────────


def optimise(circ: QuantumCircuit) -> QuantumCircuit:
    # try:
    #     from cognac.passmanager import cognac_optimization_stage  # type: ignore
    #     return cognac_optimization_stage().run(circ)
    # except Exception:
    #     return circ

    pm3 = generate_preset_pass_manager(
        optimization_level=3, backend=backend, seed_transpiler=777
    )
    return pm3.run(circ)

def strip_qpd_markers(sc: QuantumCircuit) -> QuantumCircuit:
    """Remove QPD decomposition markers inserted by partition_problem so the
    transpiler can handle the subcircuit without hitting unknown gate errors."""
    qc = QuantumCircuit(sc.num_qubits, name=sc.name)
    qc.global_phase = sc.global_phase
    idx_of = {q: sc.find_bit(q).index for q in sc.qubits}
    for instr in sc.data:
        if "qpd" in instr.operation.name:
            continue
        qc.append(instr.operation, [qc.qubits[idx_of[q]] for q in instr.qubits])
    return qc


# ── Circuit helpers ───────────────────────────────────────────────────────────

def drop_classical(circ: QuantumCircuit) -> QuantumCircuit:
    """Strip measurements, conditions, and classical bits."""
    qc = QuantumCircuit(circ.num_qubits, name=circ.name)
    qc.global_phase = circ.global_phase
    idx_of = {q: circ.find_bit(q).index for q in circ.qubits}
    for instr in circ.data:
        op   = instr.operation
        qnew = [qc.qubits[idx_of[q]] for q in instr.qubits]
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
    return drop_classical(QuantumCircuit.from_qasm_file(path))


def make_partition_labels(n_qubits: int, k: int) -> str:
    """
    Distribute n_qubits across k partitions as evenly as possible.
    e.g. n=7, k=3 → 'AAABBCC'
    """
    base, extra = divmod(n_qubits, k)
    labels = []
    for p in range(k):
        labels.extend([PARTITION_LABELS[p]] * (base + (1 if p < extra else 0)))
    return "".join(labels)


def count_cross_partition_2q(circ: QuantumCircuit, partition_map: str) -> int:
    """Number of 2-qubit gates whose qubits span different partitions (= comm cost)."""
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
    2-qubit gate count per sub-circuit, excluding QPD decomposition markers
    (qpd_1q / qpd_2q) which are cutting artefacts, not real interactions.
    """
    return {
        lbl: sum(
            1 for instr in sc.data
            if len(instr.qubits) == 2 and "qpd" not in instr.operation.name
        )
        for lbl, sc in subcircuits.items()
    }


def do_partition(circ: QuantumCircuit, k: int) -> tuple:
    n          = circ.num_qubits
    labels_str = make_partition_labels(n, k)
    obs        = SparsePauliOp(["Z" * n])
    pp         = partition_problem(circuit=circ, partition_labels=labels_str,
                                   observables=obs.paulis)
    return pp.subcircuits, labels_str


# ── Per-(k, method) analysis ──────────────────────────────────────────────────

def analyse_one(circ: QuantumCircuit, k: int) -> dict:
    """
    Run a single (k, global) experiment:
      1. Optimise the full circuit first.
      2. Partition the optimised circuit.
      3. Strip QPD markers from each sub-circuit.
      4. Count 2Q gates per partition from the sub-circuits (AFTER distribution).

    Comm cost is the number of cross-partition 2Q gates on the optimised circuit,
    evaluated using the same partition map applied in step 2.
    """
    t_start = time.perf_counter()
    method  = "global"

    # ── Step 1: optimise the full circuit ────────────────────────────────────
    opt_circ = optimise(circ)

    # ── Step 2: partition the optimised circuit ───────────────────────────────
    subcircuits, labels_str = do_partition(opt_circ, k)

    # ── Step 3: strip QPD markers (no re-optimisation) ───────────────────────
    subcircuits = {lbl: strip_qpd_markers(sc) for lbl, sc in subcircuits.items()}

    # ── Step 4: comm cost on the optimised circuit with the same partition map ─
    comm_cost = count_cross_partition_2q(opt_circ, labels_str)

    elapsed      = time.perf_counter() - t_start

    # 2Q gates per partition counted from subcircuits AFTER distribution
    per_part_2q  = count_2q_per_subcircuit(subcircuits)
    n_partitions = len(subcircuits)

    # ── Additional metrics per subcircuit ─────────────────────────────────────
    per_part_1q    = {}   # 1-qubit gate count (barriers/QPD excluded)
    per_part_depth = {}   # circuit depth (QPD markers counted as barriers = 0)
    per_part_total = {}   # total gate count (1Q + 2Q, QPD excluded)

    for lbl, sc in subcircuits.items():
        one_q = sum(
            1 for instr in sc.data
            if len(instr.qubits) == 1 and "qpd" not in instr.operation.name
            and instr.operation.name != "barrier"
        )
        per_part_1q[lbl]    = one_q
        per_part_total[lbl] = per_part_2q.get(lbl, 0) + one_q
        # depth: treat QPD markers as barriers (zero-duration) so they don't
        # inflate depth; Qiskit's .depth() counts every instruction by default
        per_part_depth[lbl] = sc.depth(
            filter_function=lambda instr: (
                "qpd" not in instr.operation.name
                and instr.operation.name != "barrier"
            )
        )

    def _avg(d):
        vals = list(d.values())
        return round(sum(vals) / len(vals), 4) if vals else float("nan")

    counts_2q = [per_part_2q.get(PARTITION_LABELS[p], 0) for p in range(n_partitions)]
    avg_2q    = sum(counts_2q) / n_partitions if n_partitions else float("nan")

    return {
        "n_partitions":           n_partitions,
        "comm_cost":              comm_cost,
        "avg_2q_per_partition":   round(avg_2q, 4),
        "avg_1q_per_partition":   _avg(per_part_1q),
        "avg_depth_per_partition":_avg(per_part_depth),
        "avg_total_per_partition":_avg(per_part_total),
        "per_partition_2q":       per_part_2q,
        "per_partition_1q":       per_part_1q,
        "per_partition_depth":    per_part_depth,
        "time_sec":               round(elapsed, 4),
    }


# ── Worker (runs in a child process) ─────────────────────────────────────────

def file_worker(args: tuple) -> dict:
    """
    Process one QASM file end-to-end (global method only):
      load → compute orig_2q → optimise → partition → count per sub-circuit → return.
    """
    path, alg_name, n_qubits_fname = args
    fname      = os.path.basename(path)
    file_start = time.perf_counter()
    logs       = []

    # ── Load ──
    try:
        circ = load_circuit(path)
    except Exception as e:
        return dict(ok=False, alg_name=alg_name, fname=fname,
                    logs=[f"  [SKIP -- load error] {e}"],
                    file_time=time.perf_counter() - file_start, error=str(e))

    n = circ.num_qubits
    if n_qubits_fname is not None and n_qubits_fname != n:
        logs.append(
            f"  [WARN] filename says {n_qubits_fname}q but circuit has {n}q "
            f"-- using circuit value"
        )
    n_qubits = n

    orig_2q = sum(
        1 for instr in circ.data
        if len(instr.qubits) == 2 and instr.operation.name != "barrier"
    )

    max_k = min(MAX_QPUS, n_qubits)
    if max_k < 2:
        return dict(ok=False, alg_name=alg_name, fname=fname,
                    logs=[f"  [SKIP -- only {n_qubits} qubit(s), need >=2]"],
                    file_time=time.perf_counter() - file_start, error=None)

    logs.append(f"  {n_qubits}q | orig_2q={orig_2q} | k=2..{max_k}")

    results = []
    for k in range(2, max_k + 1):
        try:
            r = analyse_one(circ, k)
            results.append((k, "global", r))
            logs.append(
                f"  k={k:2d}  global  "
                f"comm={r['comm_cost']:4d}  "
                f"avg2q={r['avg_2q_per_partition']:.2f}  "
                f"avg1q={r['avg_1q_per_partition']:.2f}  "
                f"depth={r['avg_depth_per_partition']:.1f}  "
                f"t={r['time_sec']:.3f}s"
            )
        except Exception as e:
            logs.append(f"  [WARN] k={k} method=global: {e}")
            logs.append(traceback.format_exc())

    return dict(
        ok=True,
        alg_name=alg_name,
        fname=fname,
        n_qubits=n_qubits,
        orig_2q=orig_2q,
        results=results,
        logs=logs,
        file_time=round(time.perf_counter() - file_start, 3),
        error=None,
    )


# ── CSV helpers ───────────────────────────────────────────────────────────────

def build_header() -> list:
    base = [
        "algorithm_name",
        "num_qubits",
        "original_2q_gate_count",
        "method",
        "num_qpus_tested",
        "num_partitions",
        "total_comm_cost",
        "avg_2q_gates_per_partition",
        "avg_1q_gates_per_partition",
        "avg_depth_per_partition",
        "avg_total_gates_per_partition",
    ]
    partition_cols = [f"2q_gates_partition_{PARTITION_LABELS[i]}" for i in range(MAX_QPUS)]
    return base + partition_cols + ["time_sec"]


def build_row(alg_name, n_qubits, orig_2q, method, k, result, header) -> list:
    per_part = result["per_partition_2q"]
    row = {
        "algorithm_name":               alg_name,
        "num_qubits":                   n_qubits,
        "original_2q_gate_count":       orig_2q,
        "method":                       method,
        "num_qpus_tested":              k,
        "num_partitions":               result["n_partitions"],
        "total_comm_cost":              result["comm_cost"],
        "avg_2q_gates_per_partition":   result["avg_2q_per_partition"],
        "avg_1q_gates_per_partition":   result["avg_1q_per_partition"],
        "avg_depth_per_partition":      result["avg_depth_per_partition"],
        "avg_total_gates_per_partition":result["avg_total_per_partition"],
        "time_sec":                     result["time_sec"],
    }
    for col in header:
        if col.startswith("2q_gates_partition_"):
            row[col] = per_part.get(col[-1], "")
    return [row.get(h, "") for h in header]


# ── Formatting helpers (main process only) ───────────────────────────────────

def fmt_seconds(s: float) -> str:
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:   return f"{h}h {m}m {sec}s"
    if m:   return f"{m}m {sec}s"
    return f"{sec}s"


def print_progress(files_done: int, total: int,
                   file_times: list, suite_start: float) -> None:
    pct     = 100.0 * files_done / total
    elapsed = time.perf_counter() - suite_start
    avg_ft  = sum(file_times) / len(file_times) if file_times else None
    eta_str = fmt_seconds(avg_ft * (total - files_done)) if avg_ft else "?"
    filled  = int(32 * files_done / total)
    bar     = "#" * filled + "-" * (32 - filled)
    print(
        f"\n  Progress: [{bar}] {pct:5.1f}%"
        f"  |  {files_done}/{total} files"
        f"  |  elapsed {fmt_seconds(elapsed)}"
        f"  |  ETA {eta_str}\n",
        flush=True,
    )


# ── Internal: parse one directory entry ──────────────────────────────────────

def _parse_qasm_entry(fname: str) -> tuple:
    path = os.path.join(MQT_DIR, fname)
    stem = fname[:-5]
    m    = re.match(r"^(.+?)_(\d+)$", stem)
    if m:
        return path, m.group(1), int(m.group(2))
    return path, stem, None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not os.path.isdir(MQT_DIR):
        print(f"[ERROR] MQT directory not found: {MQT_DIR}")
        return

    qasm_files = [
        _parse_qasm_entry(fname)
        for fname in sorted(os.listdir(MQT_DIR))
        if fname.endswith(".qasm")
    ]
    if not qasm_files:
        print(f"[ERROR] No .qasm files found in {MQT_DIR}")
        return

    total       = len(qasm_files)
    header      = build_header()
    file_times  = []
    rows_written = 0
    suite_start = time.perf_counter()
    workers     = min(NUM_WORKERS, total)

    print(f"Found {total} QASM file(s) in {MQT_DIR}")
    print(f"Running with {workers} parallel worker(s) [global only]\n")

    # Open CSV once and keep it open for the entire run so rows are flushed
    # to disk as soon as each worker finishes — no data lost on a crash.
    with open(OUTPUT_CSV, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(header)
        csv_file.flush()

        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_fname = {
                pool.submit(file_worker, task): os.path.basename(task[0])
                for task in qasm_files
            }

            files_done = 0
            for future in as_completed(future_to_fname):
                fname      = future_to_fname[future]
                files_done += 1

                try:
                    res = future.result()
                except Exception as exc:
                    print(f"[{files_done}/{total}] {fname} -- WORKER CRASHED: {exc}")
                    traceback.print_exc()
                    file_times.append(0.0)
                    print_progress(files_done, total, file_times, suite_start)
                    continue

                # Print buffered worker logs now (keeps output readable)
                print(f"[{files_done}/{total}] {fname}  ({res['file_time']:.1f}s)")
                for line in res.get("logs", []):
                    print(line)

                # Write rows immediately and flush so the CSV is always up-to-date
                if res["ok"]:
                    for k, method, r in res["results"]:
                        row = build_row(
                            res["alg_name"], res["n_qubits"], res["orig_2q"],
                            method, k, r, header,
                        )
                        writer.writerow(row)
                        rows_written += 1
                    csv_file.flush()

                file_times.append(res["file_time"])
                print_progress(files_done, total, file_times, suite_start)

    total_elapsed = time.perf_counter() - suite_start
    print(
        f"Done -- {rows_written} rows written to {OUTPUT_CSV}  "
        f"(total time: {fmt_seconds(total_elapsed)})"
    )

if __name__ == "__main__":
    main()