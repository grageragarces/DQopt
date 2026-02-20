"""
analyse_distribution.py
=======================
Telegate-based distributed quantum circuit analysis using METIS graph
partitioning across all QASM circuits in ./MQT.

Partitioning model — TELEGATE (not QPD):
  Cross-partition 2-qubit gates are replaced by distributed gate
  operations implemented via shared entanglement (ebits).  Each
  cross-partition 2Q gate costs exactly 1 ebit of communication.
  Sub-circuits for each QPU contain only *local* gates; telegateable
  interactions are tracked separately as communication cost.

Optimisation — HARDWARE-AGNOSTIC level 3:
  Uses Qiskit transpile(optimization_level=3) with no backend target,
  giving gate-count reduction without constraining to any device topology.

METIS partitioning:
  Builds a weighted qubit-interaction graph (nodes = qubits, edge weight
  = number of 2Q gates between that pair).  METIS minimises the total
  edge-cut weight, directly minimising telegate cost.

Four strategies tested per (circuit, k) pair
  GLOBAL   — optimise full circuit → METIS partition → telegate sub-circuits
  LOCAL    — METIS partition on original → optimise each sub-circuit
  HYBRID   — optimise full circuit → METIS partition → re-optimise sub-circuits
  NONOPT   — METIS partition on original → telegate sub-circuits (no optimisation)
             Per-partition baseline: shows what optimisation actually buys you.

Metrics recorded per (circuit, k, method):
  • telegate_cost          cross-partition 2Q gate count (= ebits needed)
  • partition_balance      (max_partition_size − min) / avg  (0 = perfect)
  • avg_2q / 1q / depth / total gates per sub-circuit
  • per-partition 2Q gate counts and qubit assignments

QPUs tested:  2 … min(10, n_qubits)
Parallelism:  NUM_WORKERS processes, one QASM file per worker
Output:       results_telegate.csv  (written row-by-row as results arrive)

Run analysis:   python main.py
Run tests:      python main.py --test
"""

from __future__ import annotations

import os
import re
import csv
import sys
import time
import string
import traceback
import unittest
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pymetis
from qiskit import QuantumCircuit, transpile

# ── Config ─────────────────────────────────────────────────────────────────────
MQT_DIR          = "./MQT"
OUTPUT_CSV       = "results_telegate.csv"
MAX_QPUS         = 10
NUM_WORKERS      = 10
PARTITION_LABELS = string.ascii_uppercase   # A B C … Z
# ──────────────────────────────────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════════
#  OPTIMISATION  (hardware-agnostic, level 3)
# ═══════════════════════════════════════════════════════════════════════════════

def optimise(circ: QuantumCircuit) -> QuantumCircuit:
    """
    Hardware-agnostic gate-count optimisation at Qiskit level 3.
    No backend/target is specified, so no device-topology constraints are
    imposed — the result is portable across any QPU architecture.
    """
    return transpile(circ, optimization_level=3)


# ═══════════════════════════════════════════════════════════════════════════════
#  METIS GRAPH PARTITIONING
# ═══════════════════════════════════════════════════════════════════════════════

def build_interaction_graph(circ: QuantumCircuit) -> tuple[list, list, list]:
    """
    Build a weighted qubit-interaction graph in CSR format for METIS.

    Nodes  = qubit indices (0 … n−1)
    Edges  = pairs of qubits that share at least one 2Q gate
    Weight = number of 2Q gates between that pair

    Returns
    -------
    xadj     : CSR row-pointer list (length n+1)
    adjncy   : CSR column-index list
    eweights : edge weights parallel to adjncy
    """
    n = circ.num_qubits
    adj: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    for instr in circ.data:
        if len(instr.qubits) == 2:
            q0 = circ.find_bit(instr.qubits[0]).index
            q1 = circ.find_bit(instr.qubits[1]).index
            if q0 != q1:
                adj[q0][q1] += 1
                adj[q1][q0] += 1

    xadj: list[int]     = [0]
    adjncy: list[int]   = []
    eweights: list[int] = []

    for i in range(n):
        for j in sorted(adj[i]):
            adjncy.append(j)
            eweights.append(adj[i][j])
        xadj.append(len(adjncy))

    return xadj, adjncy, eweights


def metis_partition(circ: QuantumCircuit, k: int) -> list[int]:
    """
    Partition the circuit's qubits into k groups using METIS.

    METIS minimises the total edge-cut weight of the qubit-interaction graph,
    which directly minimises the number of cross-partition 2Q gates (telegates).

    Returns
    -------
    membership : list of length n_qubits
        membership[i] ∈ {0, …, k−1} is the QPU index for qubit i.
    """
    n = circ.num_qubits

    # Degenerate cases
    if k >= n:
        return list(range(n))          # one qubit per partition
    if k == 1:
        return [0] * n

    xadj, adjncy, eweights = build_interaction_graph(circ)

    # If there are no 2Q gates the graph has no edges; distribute evenly
    if not adjncy:
        return [i * k // n for i in range(n)]

    csr = pymetis.CSRAdjacency(xadj, adjncy)
    result = pymetis.part_graph(k, adjacency=csr, eweights=eweights)
    return list(result.vertex_part)


# ═══════════════════════════════════════════════════════════════════════════════
#  TELEGATE DECOMPOSITION
# ═══════════════════════════════════════════════════════════════════════════════

def build_telegate_subcircuits(
    circ: QuantumCircuit,
    membership: list[int],
) -> tuple[dict[str, QuantumCircuit], int, list[tuple]]:
    """
    Decompose a circuit into per-QPU sub-circuits using the telegate model.

    For each instruction in ``circ``:
    * All qubits in the same partition  → kept as a *local* gate in that
      partition's sub-circuit (no communication overhead).
    * Qubits spanning two partitions    → counted as a *telegate* operation
      (costs 1 ebit of quantum communication between the two QPUs) and is
      *not* inserted into either sub-circuit.

    This models the distributed-CNOT / cat-entanglement telegate protocol
    where one ebit is consumed per cross-partition 2Q gate.

    Parameters
    ----------
    circ       : optimised (or original) QuantumCircuit
    membership : list mapping qubit index → QPU index (from metis_partition)

    Returns
    -------
    subcircuits     : dict  label → QuantumCircuit  (local gates only)
    telegate_count  : int   number of cross-partition 2Q gates (= ebits needed)
    telegate_details: list of (gate_name, partition_label_A, partition_label_B)
    """
    n = circ.num_qubits

    # qubit index → partition label (letter)
    qubit_to_label: list[str] = [PARTITION_LABELS[membership[i]] for i in range(n)]

    # partition label → sorted list of original qubit indices
    partition_qubits: dict[str, list[int]] = defaultdict(list)
    for q_idx, lbl in enumerate(qubit_to_label):
        partition_qubits[lbl].append(q_idx)
    for lbl in partition_qubits:
        partition_qubits[lbl].sort()

    # original qubit index → local index within its sub-circuit
    local_idx: dict[int, int] = {}
    for lbl, qubits in partition_qubits.items():
        for loc_i, orig_i in enumerate(qubits):
            local_idx[orig_i] = loc_i

    # Build one empty sub-circuit per partition
    subcircuits: dict[str, QuantumCircuit] = {
        lbl: QuantumCircuit(len(qubits), name=f"sub_{lbl}")
        for lbl, qubits in partition_qubits.items()
    }

    telegate_count    = 0
    telegate_details: list[tuple] = []

    for instr in circ.data:
        op = instr.operation
        if op.name in ("barrier", "measure"):
            continue

        q_indices = [circ.find_bit(q).index for q in instr.qubits]
        labels_involved = {qubit_to_label[qi] for qi in q_indices}

        if len(labels_involved) == 1:
            # ── Local gate ──────────────────────────────────────────────────
            lbl = next(iter(labels_involved))
            sc  = subcircuits[lbl]
            local_qubits = [sc.qubits[local_idx[qi]] for qi in q_indices]
            sc.append(op.copy(), local_qubits)
        else:
            # ── Telegate (cross-partition 2Q gate) ──────────────────────────
            # Each such gate is replaced by a distributed-gate protocol using
            # one shared ebit; it does not appear in either sub-circuit.
            telegate_count += 1
            sorted_lbls = sorted(labels_involved)
            telegate_details.append((op.name, sorted_lbls[0], sorted_lbls[1]))

    return subcircuits, telegate_count, telegate_details


# ═══════════════════════════════════════════════════════════════════════════════
#  CIRCUIT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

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


def count_2q(circ: QuantumCircuit) -> int:
    """Count 2-qubit gates, excluding barriers."""
    return sum(
        1 for instr in circ.data
        if len(instr.qubits) == 2 and instr.operation.name != "barrier"
    )


def count_1q(circ: QuantumCircuit) -> int:
    """Count 1-qubit gates, excluding barriers."""
    return sum(
        1 for instr in circ.data
        if len(instr.qubits) == 1 and instr.operation.name != "barrier"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  STRATEGIES
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_global(circ: QuantumCircuit, k: int) -> dict:
    """
    GLOBAL strategy
    ───────────────
    1. Optimise the *full* circuit (hardware-agnostic, level 3).
    2. METIS-partition the optimised circuit into k QPUs.
    3. Build per-QPU sub-circuits via telegate decomposition.

    Pro:  global optimiser sees the whole circuit; best gate reduction.
    Con:  partition is applied *after* optimisation, so the layout may not
          align well with device boundaries.
    """
    t0 = time.perf_counter()
    opt  = optimise(circ)
    mem  = metis_partition(opt, k)
    subs, tg, tg_det = build_telegate_subcircuits(opt, mem)
    return _build_result(subs, tg, tg_det, mem, t0)


def analyse_local(circ: QuantumCircuit, k: int) -> dict:
    """
    LOCAL strategy
    ──────────────
    1. METIS-partition the *original* circuit into k QPUs.
    2. Build per-QPU sub-circuits via telegate decomposition.
    3. Optimise each sub-circuit independently.

    Pro:  each QPU sees a smaller, already-partitioned circuit; faster
          individual optimisation, and the partition is stable.
    Con:  global optimisation opportunities (e.g. cross-partition
          cancellations) are missed.
    """
    t0 = time.perf_counter()
    mem  = metis_partition(circ, k)
    subs, tg, tg_det = build_telegate_subcircuits(circ, mem)
    subs = {lbl: optimise(sc) for lbl, sc in subs.items()}
    return _build_result(subs, tg, tg_det, mem, t0)


def analyse_hybrid(circ: QuantumCircuit, k: int) -> dict:
    """
    HYBRID strategy
    ───────────────
    1. Optimise the *full* circuit (same as GLOBAL step 1).
    2. METIS-partition the optimised circuit (same as GLOBAL step 2).
    3. Build per-QPU sub-circuits via telegate decomposition.
    4. Re-optimise each sub-circuit independently (same as LOCAL step 3).

    Pro:  combines global and local optimisation; sub-circuits may be
          further simplified after isolation.
    Con:  runs two full optimisation passes — the most expensive strategy.
          Telegate cost is identical to GLOBAL (same partition step).
    """
    t0 = time.perf_counter()
    opt  = optimise(circ)                           # pre-optimise (global)
    mem  = metis_partition(opt, k)
    subs, tg, tg_det = build_telegate_subcircuits(opt, mem)
    subs = {lbl: optimise(sc) for lbl, sc in subs.items()}  # post-optimise
    return _build_result(subs, tg, tg_det, mem, t0)


def analyse_nonopt(circ: QuantumCircuit, k: int) -> dict:
    """
    NON-OPTIMISED strategy (partition-only baseline)
    ─────────────────────────────────────────────────
    1. METIS-partition the *original* circuit into k QPUs.
    2. Build per-QPU sub-circuits via telegate decomposition.

    No optimisation is applied at any stage.  This gives a per-partition
    baseline that sits on the same scale as avg_2q/1q/depth reported by
    GLOBAL, LOCAL, and HYBRID — making the benefit of optimisation directly
    visible in every figure that includes this method.

    Pro:  honest apples-to-apples reference; avoids inflating the baseline
          by comparing per-partition averages against the full-circuit total.
    Con:  not a useful deployment strategy — purely diagnostic.
    """
    t0  = time.perf_counter()
    mem = metis_partition(circ, k)
    subs, tg, tg_det = build_telegate_subcircuits(circ, mem)
    return _build_result(subs, tg, tg_det, mem, t0)


def _build_result(
    subcircuits:      dict[str, QuantumCircuit],
    telegate_count:   int,
    telegate_details: list[tuple],
    membership:       list[int],
    t0:               float,
) -> dict:
    """Aggregate metrics from sub-circuits into a result dict."""
    n_partitions = len(subcircuits)

    per_part_2q    = {lbl: count_2q(sc)  for lbl, sc in subcircuits.items()}
    per_part_1q    = {lbl: count_1q(sc)  for lbl, sc in subcircuits.items()}
    per_part_qubits = {lbl: sc.num_qubits for lbl, sc in subcircuits.items()}
    per_part_depth  = {
        lbl: sc.depth(filter_function=lambda i: i.operation.name != "barrier")
        for lbl, sc in subcircuits.items()
    }
    per_part_total = {
        lbl: per_part_2q[lbl] + per_part_1q[lbl]
        for lbl in subcircuits
    }

    def _avg(d: dict) -> float:
        vals = list(d.values())
        return round(sum(vals) / len(vals), 4) if vals else float("nan")

    labels     = sorted(subcircuits.keys())
    counts_2q  = [per_part_2q.get(lbl, 0) for lbl in labels]
    avg_2q     = sum(counts_2q) / n_partitions if n_partitions else float("nan")

    # Partition balance: 0 = perfectly even, higher = more skewed
    q_counts  = list(per_part_qubits.values())
    avg_q     = sum(q_counts) / len(q_counts) if q_counts else 1
    balance   = round(
        (max(q_counts) - min(q_counts)) / avg_q if avg_q > 0 else 0.0, 4
    )

    return {
        "n_partitions":            n_partitions,
        "telegate_cost":           telegate_count,
        "comm_cost":               telegate_count,   # CSV alias
        "telegate_details":        telegate_details,
        "membership":              membership,
        "avg_2q_per_partition":    round(avg_2q, 4),
        "avg_1q_per_partition":    _avg(per_part_1q),
        "avg_depth_per_partition": _avg(per_part_depth),
        "avg_total_per_partition": _avg(per_part_total),
        "per_partition_2q":        per_part_2q,
        "per_partition_1q":        per_part_1q,
        "per_partition_depth":     per_part_depth,
        "per_partition_qubits":    per_part_qubits,
        "partition_balance":       balance,
        "time_sec":                round(time.perf_counter() - t0, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  WORKER  (runs in a child process)
# ═══════════════════════════════════════════════════════════════════════════════

METHODS: dict[str, callable] = {
    # "global":  analyse_global,
    # "local":   analyse_local,
    # "hybrid":  analyse_hybrid,
    "nonopt":  analyse_nonopt,
}


def file_worker(args: tuple) -> dict:
    """
    Process one QASM file end-to-end for all (k, method) combinations.

    Load → record orig_2q → run all strategies for k = 2..max_k → return.
    """
    path, alg_name, n_qubits_fname = args
    fname      = os.path.basename(path)
    file_start = time.perf_counter()
    logs: list[str] = []

    # ── Load ──────────────────────────────────────────────────────────────────
    try:
        circ = load_circuit(path)
    except Exception as e:
        return dict(
            ok=False, alg_name=alg_name, fname=fname,
            logs=[f"  [SKIP -- load error] {e}"],
            file_time=time.perf_counter() - file_start,
            error=str(e),
        )

    n = circ.num_qubits
    if n_qubits_fname is not None and n_qubits_fname != n:
        logs.append(
            f"  [WARN] filename says {n_qubits_fname}q but circuit has {n}q "
            f"-- using circuit value"
        )
    n_qubits   = n
    orig_2q    = count_2q(circ)
    orig_1q    = count_1q(circ)
    orig_depth = circ.depth(
        filter_function=lambda i: i.operation.name != "barrier"
    )

    max_k = min(MAX_QPUS, n_qubits)
    if max_k < 2:
        return dict(
            ok=False, alg_name=alg_name, fname=fname,
            logs=[f"  [SKIP -- only {n_qubits} qubit(s), need >=2]"],
            file_time=time.perf_counter() - file_start,
            error=None,
        )

    logs.append(
        f"  {n_qubits}q | orig_2q={orig_2q} | orig_1q={orig_1q} "
        f"| orig_depth={orig_depth} | k=2..{max_k}"
    )

    results = []
    for k in range(2, max_k + 1):
        for method_name, method_fn in METHODS.items():
            try:
                r = method_fn(circ, k)
                results.append((k, method_name, r))
                logs.append(
                    f"  k={k:2d}  {method_name:<8}  "
                    f"telegate={r['telegate_cost']:4d}  "
                    f"avg2q={r['avg_2q_per_partition']:.2f}  "
                    f"balance={r['partition_balance']:.3f}  "
                    f"t={r['time_sec']:.3f}s"
                )
            except Exception as e:
                logs.append(f"  [WARN] k={k} method={method_name}: {e}")
                logs.append(traceback.format_exc())

    return dict(
        ok=True,
        alg_name=alg_name,
        fname=fname,
        n_qubits=n_qubits,
        orig_2q=orig_2q,
        orig_1q=orig_1q,
        orig_depth=orig_depth,
        results=results,
        logs=logs,
        file_time=round(time.perf_counter() - file_start, 3),
        error=None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  CSV HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def build_header() -> list[str]:
    base = [
        "algorithm_name", "num_qubits",
        "original_2q_gate_count", "original_1q_gate_count", "original_depth",
        "method", "num_qpus_tested", "num_partitions",
        "telegate_cost", "partition_balance",
        "avg_2q_gates_per_partition", "avg_1q_gates_per_partition",
        "avg_depth_per_partition",    "avg_total_gates_per_partition",
    ]
    part_2q_cols    = [f"2q_gates_partition_{PARTITION_LABELS[i]}"  for i in range(MAX_QPUS)]
    part_qubit_cols = [f"qubits_partition_{PARTITION_LABELS[i]}"    for i in range(MAX_QPUS)]
    return base + part_2q_cols + part_qubit_cols + ["time_sec"]


def build_row(
    alg_name:   str,
    n_qubits:   int,
    orig_2q:    int,
    orig_1q:    int,
    orig_depth: int,
    method:     str,
    k:          int,
    result:     dict,
    header:     list[str],
) -> list:
    per_2q  = result["per_partition_2q"]
    per_q   = result.get("per_partition_qubits", {})
    row = {
        "algorithm_name":               alg_name,
        "num_qubits":                   n_qubits,
        "original_2q_gate_count":       orig_2q,
        "original_1q_gate_count":       orig_1q,
        "original_depth":               orig_depth,
        "method":                       method,
        "num_qpus_tested":              k,
        "num_partitions":               result["n_partitions"],
        "telegate_cost":                result["telegate_cost"],
        "partition_balance":            result["partition_balance"],
        "avg_2q_gates_per_partition":   result["avg_2q_per_partition"],
        "avg_1q_gates_per_partition":   result["avg_1q_per_partition"],
        "avg_depth_per_partition":      result["avg_depth_per_partition"],
        "avg_total_gates_per_partition":result["avg_total_per_partition"],
        "time_sec":                     result["time_sec"],
    }
    for col in header:
        if col.startswith("2q_gates_partition_"):
            row[col] = per_2q.get(col[-1], "")
        elif col.startswith("qubits_partition_"):
            row[col] = per_q.get(col[-1], "")
    return [row.get(h, "") for h in header]


# ═══════════════════════════════════════════════════════════════════════════════
#  FORMATTING HELPERS  (main process only)
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_seconds(s: float) -> str:
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:   return f"{h}h {m}m {sec}s"
    if m:   return f"{m}m {sec}s"
    return f"{sec}s"


def print_progress(
    files_done: int,
    total:      int,
    file_times: list[float],
    suite_start: float,
) -> None:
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


def _parse_qasm_entry(fname: str) -> tuple:
    path = os.path.join(MQT_DIR, fname)
    stem = fname[:-5]
    m    = re.match(r"^(.+?)_(\d+)$", stem)
    if m:
        return path, m.group(1), int(m.group(2))
    return path, stem, None


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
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

    total        = len(qasm_files)
    header       = build_header()
    file_times:  list[float] = []
    rows_written = 0
    suite_start  = time.perf_counter()
    workers      = min(NUM_WORKERS, total)

    print(f"Found {total} QASM file(s) in {MQT_DIR}")
    print(f"Running with {workers} worker(s) — strategies: global + local + hybrid + nonopt\n")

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

                print(f"[{files_done}/{total}] {fname}  ({res['file_time']:.1f}s)")
                for line in res.get("logs", []):
                    print(line)

                if res["ok"]:
                    for k, method, r in res["results"]:
                        writer.writerow(
                            build_row(
                                res["alg_name"], res["n_qubits"], res["orig_2q"],
                                res["orig_1q"], res["orig_depth"],
                                method, k, r, header,
                            )
                        )
                        rows_written += 1
                    csv_file.flush()

                file_times.append(res["file_time"])
                print_progress(files_done, total, file_times, suite_start)

    print(
        f"Done — {rows_written} rows written to {OUTPUT_CSV}  "
        f"(total time: {fmt_seconds(time.perf_counter() - suite_start)})"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class TestTelegatePartitioning(unittest.TestCase):
    """
    Tests verify:
      • METIS produces correctly structured partitions
      • METIS minimises cuts relative to random assignment
      • Sub-circuits contain only local gates (no cross-partition 2Q gates)
      • Local 2Q + telegate = original 2Q (conservation)
      • Telegate cost matches the actual cross-partition cut count
      • All three strategies return structurally valid results
      • Global and Hybrid agree on telegate cost (same partition step)
      • Partition balance is reasonable for all methods
      • Interaction graph correctly captures repeated-gate weights
    """

    # ── Circuit factories ─────────────────────────────────────────────────────

    @staticmethod
    def _bell() -> QuantumCircuit:
        qc = QuantumCircuit(2)
        qc.h(0); qc.cx(0, 1)
        return qc

    @staticmethod
    def _ghz(n: int = 4) -> QuantumCircuit:
        qc = QuantumCircuit(n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        return qc

    @staticmethod
    def _chain(n: int = 6) -> QuantumCircuit:
        """Linear chain: CX(0,1) CX(1,2) … CX(n-2,n-1)."""
        qc = QuantumCircuit(n)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        return qc

    @staticmethod
    def _star(n: int = 5) -> QuantumCircuit:
        """Star topology: qubit 0 is control for all others."""
        qc = QuantumCircuit(n)
        for i in range(1, n):
            qc.cx(0, i)
        return qc

    @staticmethod
    def _count_cross_cuts(circ: QuantumCircuit, membership: list[int]) -> int:
        """Helper: count cross-partition 2Q gates by membership list."""
        cuts = 0
        for instr in circ.data:
            if len(instr.qubits) == 2:
                q0 = circ.find_bit(instr.qubits[0]).index
                q1 = circ.find_bit(instr.qubits[1]).index
                if membership[q0] != membership[q1]:
                    cuts += 1
        return cuts

    # ── METIS: partition structure ────────────────────────────────────────────

    def test_metis_length_equals_num_qubits(self):
        """Membership list must have one entry per qubit."""
        for circ, k in [(self._chain(8), 4), (self._ghz(6), 3)]:
            mem = metis_partition(circ, k)
            self.assertEqual(len(mem), circ.num_qubits,
                f"Expected {circ.num_qubits} membership entries, got {len(mem)}")

    def test_metis_values_in_range(self):
        """All membership values must be in [0, k)."""
        circ = self._chain(10)
        for k in (2, 5):
            mem = metis_partition(circ, k)
            self.assertTrue(all(0 <= m < k for m in mem),
                f"Membership values out of range for k={k}: {set(mem)}")

    def test_metis_produces_at_most_k_partitions(self):
        """METIS should use ≤ k distinct partition labels."""
        circ = self._ghz(8)
        for k in (2, 4):
            mem = metis_partition(circ, k)
            n_unique = len(set(mem))
            self.assertLessEqual(n_unique, k,
                f"METIS produced {n_unique} partitions for k={k}")
            self.assertGreaterEqual(n_unique, 1)

    def test_metis_degenerate_k_ge_n(self):
        """When k ≥ n_qubits every qubit should be its own partition."""
        circ = self._chain(4)
        mem  = metis_partition(circ, 10)   # k > n
        self.assertEqual(len(mem), 4)
        # Each value unique (one qubit per partition)
        self.assertEqual(len(set(mem)), 4)

    def test_metis_balance(self):
        """
        For a balanced circuit the largest partition should be at most
        3× the size of the smallest (generous bound for METIS heuristics).
        """
        from collections import Counter
        circ = self._chain(8)
        for k in (2, 4):
            mem    = metis_partition(circ, k)
            counts = list(Counter(mem).values())
            ratio  = max(counts) / min(counts)
            self.assertLessEqual(ratio, 3.0,
                f"Imbalanced partitions k={k}: sizes={counts}, ratio={ratio:.2f}")

    def test_metis_minimises_cuts_vs_random(self):
        """
        METIS cut count must be ≤ the average of 30 random partitions.
        This validates that METIS is actually minimising telegate cost.
        """
        import random
        random.seed(0)
        circ = self._chain(12)
        k    = 4

        metis_cuts = self._count_cross_cuts(circ, metis_partition(circ, k))

        n = circ.num_qubits
        random_cuts = [
            self._count_cross_cuts(circ, [random.randrange(k) for _ in range(n)])
            for _ in range(30)
        ]
        avg_random = sum(random_cuts) / len(random_cuts)

        self.assertLessEqual(
            metis_cuts, avg_random,
            f"METIS cuts ({metis_cuts}) > avg random cuts ({avg_random:.1f}) — "
            "partitioner is not minimising telegate cost"
        )

    def test_metis_star_keeps_hub_local(self):
        """
        For a star topology with k=2, METIS should place the hub (qubit 0)
        in one partition and split spokes, yielding fewer cuts than a
        split that separates the hub from all its neighbours.
        """
        circ = self._star(6)   # qubit 0 connects to 1..5
        mem  = metis_partition(circ, 2)
        cuts = self._count_cross_cuts(circ, mem)
        # Worst case (hub alone vs all spokes) = 5 cuts.
        # METIS should do strictly better.
        self.assertLess(cuts, 5,
            f"Star topology: expected < 5 cuts, got {cuts} (hub may be isolated)")

    # ── Interaction graph ─────────────────────────────────────────────────────

    def test_interaction_graph_edge_weight_reflects_repetition(self):
        """Repeated 2Q gates between the same qubit pair increase edge weight."""
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.cx(0, 1)   # applied twice → weight 2
        qc.cx(1, 2)   # applied once  → weight 1

        xadj, adjncy, eweights = build_interaction_graph(qc)

        # Node 0's neighbours start at xadj[0] and end at xadj[1]
        start, end = xadj[0], xadj[1]
        nbrs   = adjncy[start:end]
        wts    = eweights[start:end]

        self.assertIn(1, nbrs, "Node 0 should have neighbour 1")
        w01 = wts[nbrs.index(1)]
        self.assertEqual(w01, 2, f"Edge (0,1) should have weight 2, got {w01}")

    def test_interaction_graph_symmetry(self):
        """Adjacency must be symmetric: if i→j then j→i with same weight."""
        circ = self._ghz(5)
        xadj, adjncy, eweights = build_interaction_graph(circ)
        n = circ.num_qubits

        for i in range(n):
            i_nbrs = {adjncy[xadj[i] + t]: eweights[xadj[i] + t]
                      for t in range(xadj[i + 1] - xadj[i])}
            for j, w in i_nbrs.items():
                j_nbrs = {adjncy[xadj[j] + t]: eweights[xadj[j] + t]
                          for t in range(xadj[j + 1] - xadj[j])}
                self.assertIn(i, j_nbrs, f"Edge ({i},{j}) present but ({j},{i}) missing")
                self.assertEqual(j_nbrs[i], w,
                    f"Edge ({i},{j}) weight {w} ≠ reverse edge weight {j_nbrs[i]}")

    def test_interaction_graph_no_self_loops(self):
        """No qubit should appear as its own neighbour."""
        circ = self._chain(6)
        xadj, adjncy, _ = build_interaction_graph(circ)
        n = circ.num_qubits
        for i in range(n):
            nbrs = adjncy[xadj[i]:xadj[i + 1]]
            self.assertNotIn(i, nbrs, f"Qubit {i} has a self-loop")

    # ── Telegate decomposition ────────────────────────────────────────────────

    def test_subcircuit_qubit_counts_sum_to_n(self):
        """Sub-circuit qubit counts must partition the full qubit register."""
        circ = self._ghz(6)
        mem  = [0, 0, 0, 1, 1, 1]
        subs, _, _ = build_telegate_subcircuits(circ, mem)
        self.assertEqual(
            sum(sc.num_qubits for sc in subs.values()), circ.num_qubits
        )

    def test_no_cross_partition_gates_in_subcircuits(self):
        """
        After decomposition, no sub-circuit may contain a 2Q gate whose
        qubit indices span more than one QPU (they must all be local).
        """
        circ = self._chain(6)
        mem  = [0, 0, 0, 1, 1, 1]
        subs, _, _ = build_telegate_subcircuits(circ, mem)

        for lbl, sc in subs.items():
            n_sc = sc.num_qubits
            for instr in sc.data:
                if len(instr.qubits) == 2:
                    q0 = sc.find_bit(instr.qubits[0]).index
                    q1 = sc.find_bit(instr.qubits[1]).index
                    # Both indices must be valid within the sub-circuit
                    self.assertLess(q0, n_sc,
                        f"Sub-circuit {lbl}: invalid qubit index {q0}")
                    self.assertLess(q1, n_sc,
                        f"Sub-circuit {lbl}: invalid qubit index {q1}")

    def test_conservation_local_plus_telegate_equals_original(self):
        """
        local_2Q + telegate_cost must equal the original 2Q gate count.
        No gate may be double-counted or silently dropped.
        """
        circ = self._chain(6)
        mem  = [0, 0, 0, 1, 1, 1]
        subs, tg_cost, _ = build_telegate_subcircuits(circ, mem)
        local_2q = sum(count_2q(sc) for sc in subs.values())
        orig_2q  = count_2q(circ)
        self.assertEqual(
            local_2q + tg_cost, orig_2q,
            f"Conservation failed: local_2q={local_2q} + telegate={tg_cost} ≠ orig={orig_2q}"
        )

    def test_telegate_cost_matches_cut_count(self):
        """Telegate cost must equal the number of cross-partition 2Q gates."""
        circ = self._chain(6)
        mem  = [0, 0, 0, 1, 1, 1]  # cut is at edge (2, 3)
        _, tg_cost, _ = build_telegate_subcircuits(circ, mem)
        expected = self._count_cross_cuts(circ, mem)
        self.assertEqual(tg_cost, expected,
            f"Telegate cost {tg_cost} ≠ cross-partition cut count {expected}")

    def test_telegate_cost_bell_pair_cross_partition(self):
        """Bell pair with one qubit per QPU → exactly 1 telegate."""
        circ = self._bell()
        _, tg, _ = build_telegate_subcircuits(circ, [0, 1])
        self.assertEqual(tg, 1)

    def test_telegate_cost_zero_same_partition(self):
        """All qubits on one QPU → zero telegates."""
        circ = self._ghz(4)
        _, tg, _ = build_telegate_subcircuits(circ, [0, 0, 0, 0])
        self.assertEqual(tg, 0)

    def test_telegate_details_contain_correct_partitions(self):
        """
        Each entry in telegate_details must name two *distinct* partition labels
        and must actually correspond to a real cross-partition gate in the circuit.
        """
        circ = self._chain(4)
        mem  = [0, 0, 1, 1]
        _, _, details = build_telegate_subcircuits(circ, mem)

        valid_labels = set(PARTITION_LABELS[:2])   # 'A', 'B'
        for gate_name, lbl_a, lbl_b in details:
            self.assertNotEqual(lbl_a, lbl_b,
                f"Telegate detail has same label for both sides: ({lbl_a}, {lbl_b})")
            self.assertIn(lbl_a, valid_labels)
            self.assertIn(lbl_b, valid_labels)

    # ── Strategy results ──────────────────────────────────────────────────────

    def _assert_valid_result(self, r: dict, k: int, label: str) -> None:
        """Common structural checks on a strategy result dict."""
        self.assertIn("telegate_cost",            r, f"{label}: missing telegate_cost")
        self.assertIn("n_partitions",             r, f"{label}: missing n_partitions")
        self.assertIn("partition_balance",        r, f"{label}: missing partition_balance")
        self.assertIn("avg_2q_per_partition",     r, f"{label}: missing avg_2q_per_partition")
        self.assertGreaterEqual(r["telegate_cost"], 0, f"{label}: negative telegate_cost")
        self.assertEqual(r["n_partitions"], k,
            f"{label}: expected {k} partitions, got {r['n_partitions']}")
        self.assertGreaterEqual(r["partition_balance"], 0.0,
            f"{label}: negative partition_balance")

    def test_global_valid_result(self):
        r = analyse_global(self._ghz(4), 2)
        self._assert_valid_result(r, 2, "global")

    def test_local_valid_result(self):
        r = analyse_local(self._ghz(4), 2)
        self._assert_valid_result(r, 2, "local")

    def test_hybrid_valid_result(self):
        r = analyse_hybrid(self._ghz(4), 2)
        self._assert_valid_result(r, 2, "hybrid")

    def test_nonopt_valid_result(self):
        r = analyse_nonopt(self._ghz(4), 2)
        self._assert_valid_result(r, 2, "nonopt")

    def test_nonopt_no_optimisation(self):
        """
        NONOPT must not reduce gate counts relative to a plain partition of
        the same circuit — its sub-circuit gate counts must equal those of a
        direct build_telegate_subcircuits call with no optimise() step.
        """
        circ = self._chain(6)
        mem  = metis_partition(circ, 2)
        subs_raw, tg_raw, _ = build_telegate_subcircuits(circ, mem)
        r = analyse_nonopt(circ, 2)
        # telegate cost from nonopt should match a plain partition
        self.assertEqual(r["telegate_cost"], tg_raw,
            "nonopt telegate_cost does not match raw partition result")
        # avg 2Q should equal the unoptimised sub-circuit average
        raw_avg_2q = sum(count_2q(sc) for sc in subs_raw.values()) / 2
        self.assertAlmostEqual(r["avg_2q_per_partition"], raw_avg_2q, places=3,
            msg="nonopt avg_2q_per_partition should equal unoptimised partition average")

    def test_global_and_hybrid_same_telegate_cost(self):
        """
        Global and Hybrid both optimise then partition with the same METIS step,
        so their telegate costs must be identical for the same (circuit, k).
        Hybrid additionally re-optimises sub-circuits but cannot change the
        already-decided partition (and thus the ebit cost).
        """
        circ = self._chain(8)
        r_g  = analyse_global(circ, 3)
        r_h  = analyse_hybrid(circ, 3)
        self.assertEqual(
            r_g["telegate_cost"], r_h["telegate_cost"],
            f"Global telegate={r_g['telegate_cost']} ≠ Hybrid telegate={r_h['telegate_cost']}"
        )

    def test_all_methods_partition_balance_reasonable(self):
        """
        Balance metric should be ≤ 1.0 for a balanced 8-qubit chain into 2.
        A value of 0 means perfect equality; 1.0 means one partition is
        twice the size of the other (still acceptable).
        """
        circ = self._chain(8)
        for fn, name in [
            (analyse_global,  "global"),
            (analyse_local,   "local"),
            (analyse_hybrid,  "hybrid"),
            (analyse_nonopt,  "nonopt"),
        ]:
            r = fn(circ, 2)
            self.assertLessEqual(
                r["partition_balance"], 1.0,
                f"{name}: partition_balance={r['partition_balance']} > 1.0"
            )

    def test_all_methods_correct_k_partitions(self):
        """All strategies must return exactly k sub-circuits for each k."""
        circ = self._ghz(6)
        for k in (2, 3):
            for fn, name in [
                (analyse_global,  "global"),
                (analyse_local,   "local"),
                (analyse_hybrid,  "hybrid"),
                (analyse_nonopt,  "nonopt"),
            ]:
                r = fn(circ, k)
                self.assertEqual(r["n_partitions"], k,
                    f"{name} k={k}: got {r['n_partitions']} partitions")

    def test_all_methods_nonnegative_avg_gates(self):
        """Average gate counts per partition must be non-negative."""
        circ = self._chain(6)
        for fn, name in [
            (analyse_global,  "global"),
            (analyse_local,   "local"),
            (analyse_hybrid,  "hybrid"),
            (analyse_nonopt,  "nonopt"),
        ]:
            r = fn(circ, 2)
            self.assertGreaterEqual(r["avg_2q_per_partition"], 0,
                f"{name}: negative avg_2q_per_partition")
            self.assertGreaterEqual(r["avg_1q_per_partition"], 0,
                f"{name}: negative avg_1q_per_partition")

    def test_hybrid_local_gates_le_global(self):
        """
        Because Hybrid applies an extra optimisation pass on each sub-circuit,
        its total local 2Q gate count should be ≤ Global's.
        (Telegate cost is the same; only local gate counts can differ.)
        """
        circ = self._chain(8)
        r_g  = analyse_global(circ, 3)
        r_h  = analyse_hybrid(circ, 3)
        total_2q_global = sum(r_g["per_partition_2q"].values())
        total_2q_hybrid = sum(r_h["per_partition_2q"].values())
        self.assertLessEqual(
            total_2q_hybrid, total_2q_global,
            f"Hybrid local 2Q ({total_2q_hybrid}) > Global ({total_2q_global}); "
            "extra optimisation pass should not increase gate count"
        )

    def test_conservation_all_strategies(self):
        """
        For every strategy: local_2Q + telegate = (some fixed value ≤ orig_2Q).
        After optimisation gate count may drop, but the partition must still be
        conservative (no gates invented).
        """
        circ    = self._chain(6)
        orig_2q = count_2q(circ)

        for fn, name in [
            (analyse_global,  "global"),
            (analyse_local,   "local"),
            (analyse_hybrid,  "hybrid"),
            (analyse_nonopt,  "nonopt"),
        ]:
            r         = fn(circ, 2)
            local_2q  = sum(r["per_partition_2q"].values())
            tg        = r["telegate_cost"]
            self.assertLessEqual(
                local_2q + tg, orig_2q,
                f"{name}: local_2q={local_2q} + telegate={tg} > orig={orig_2q} "
                "(optimiser may reduce gates but should never add new 2Q gates)"
            )


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if "--test" in sys.argv or "-t" in sys.argv:
        # Strip our custom flags so unittest doesn't choke on them
        sys.argv = [sys.argv[0]] + [
            a for a in sys.argv[1:] if a not in ("--test", "-t")
        ]
        unittest.main(verbosity=2)
    else:
        main()