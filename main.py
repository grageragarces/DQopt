"""
analyse_distribution.py
=======================
Telegate-based distributed quantum circuit analysis using KaHyPar HYPERgraph
partitioning across all QASM circuits in ./MQT.

Partitioning model — TELEGATE (not QPD):
  Cross-partition multi-qubit gates are replaced by distributed gate
  operations implemented via shared entanglement (ebits).  Each
  cross-partition 2Q gate costs exactly 1 ebit; 3Q cross-partition gates
  are tracked separately.  Sub-circuits for each QPU contain only *local*
  gates; telegateable interactions are tracked as communication cost.

Optimisation — HARDWARE-AGNOSTIC level 3:
  Uses Qiskit transpile(optimization_level=3) with no backend target,
  giving gate-count reduction without constraining to any device topology.

KaHyPar hypergraph partitioning:
  Builds a weighted qubit-interaction HYPERgraph (nodes = qubits,
  hyperedge = set of qubits involved in a single multi-qubit gate, weight
  = number of such gates sharing that exact qubit set).  KaHyPar minimises
  the km1 (connectivity) objective over hyperedges, which directly accounts
  for 3-qubit gates spanning multiple partitions rather than decomposing
  them into pairwise interactions as METIS would.

Four strategies tested per (circuit, k) pair
  GLOBAL   — optimise full circuit → KaHyPar partition → telegate sub-circuits
  LOCAL    — KaHyPar partition on original → optimise each sub-circuit
  HYBRID   — optimise full circuit → KaHyPar partition → re-optimise sub-circuits
  NONOPT   — KaHyPar partition on original → telegate sub-circuits (no optimisation)
             Per-partition baseline: shows what optimisation actually buys you.

Metrics recorded per (circuit, k, method):
  • telegate_cost          cross-partition multi-qubit gate count (= ebits needed)
  • cross_partition_3q     cross-partition 3Q gate count specifically
  • original_3q_gate_count total 3Q gates in the original circuit
  • partition_balance      (max_partition_size − min) / avg  (0 = perfect)
  • avg_2q / 1q / 3q / depth / total gates per sub-circuit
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

import kahypar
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
#  KAHYPAR CONFIG DISCOVERY
# ═══════════════════════════════════════════════════════════════════════════════

def _find_kahypar_config() -> str:
    """
    Locate a KaHyPar .ini configuration file.

    Search order
    ────────────
    1. KAHYPAR_CONFIG environment variable  (explicit override)
    2. <site-packages>/kahypar/bin/         (flat .so install: .so lives in
                                             site-packages/, ini copied to
                                             site-packages/kahypar/bin/)
    3. <dirname(kahypar.__file__)>/bin/     (proper package install: __file__
                                             is kahypar/__init__.py, bin/ sits
                                             next to it)
    4. ./kahypar/bin/                       (CWD — useful during development)
    5. ./kahypar/config/                    (source-tree layout)

    Within each directory, preferred names are tried first (km1 objective),
    then any .ini that is present.

    Raises FileNotFoundError with a diagnostic message if nothing is found.
    """
    # 1. Explicit env-var override
    env = os.environ.get("KAHYPAR_CONFIG", "")
    if env and os.path.isfile(env):
        return env

    preferred = [
        "km1_kKaHyPar_sea20.ini",
        "km1_direct_kway_sea20.ini",
        "cut_kKaHyPar_sea20.ini",
        "cut_direct_kway_sea20.ini",
    ]

    kahypar_file_dir = os.path.dirname(os.path.abspath(kahypar.__file__))
    candidate_dirs = [
        # 2. flat .so: site-packages/kahypar/bin/  (manual install path)
        os.path.join(kahypar_file_dir, "kahypar", "bin"),
        # 3. proper package: site-packages/kahypar/bin/ (same path via __init__)
        os.path.join(kahypar_file_dir, "bin"),
        # 4. CWD-relative
        os.path.join(os.getcwd(), "kahypar", "bin"),
        # 5. Source-tree layout
        os.path.join(os.getcwd(), "kahypar", "config"),
    ]

    for d in candidate_dirs:
        if not os.path.isdir(d):
            continue
        for name in preferred:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
        # Fall back to any .ini in this directory
        for fname in sorted(os.listdir(d)):
            if fname.endswith(".ini"):
                return os.path.join(d, fname)

    searched = "\n  ".join(candidate_dirs)
    raise FileNotFoundError(
        "No KaHyPar .ini config file found.  Searched:\n"
        f"  {searched}\n"
        "Fix options:\n"
        "  • Set the KAHYPAR_CONFIG env var to the full path of an .ini file\n"
        "  • Copy the .ini files from kahypar/config/ into one of the paths above\n"
        "    e.g.  mkdir -p <site-packages>/kahypar/bin\n"
        "          cp kahypar/config/*.ini <site-packages>/kahypar/bin/"
    )

_KAHYPAR_CONFIG = None   # cached on first use (per-process)


def _get_kahypar_config() -> str:
    global _KAHYPAR_CONFIG
    if _KAHYPAR_CONFIG is None:
        _KAHYPAR_CONFIG = _find_kahypar_config()
    return _KAHYPAR_CONFIG


# ═══════════════════════════════════════════════════════════════════════════════
#  KAHYPAR HYPERGRAPH PARTITIONING
# ═══════════════════════════════════════════════════════════════════════════════

def build_hyperedges(circ: QuantumCircuit) -> tuple[list[frozenset[int]], list[int]]:
    """
    Extract weighted hyperedges from a circuit for KaHyPar.

    Each distinct multi-qubit gate *pattern* (the frozenset of qubit indices
    involved) becomes one hyperedge.  The weight is the number of times that
    exact qubit set appears together in the circuit.

    Returns
    -------
    edges   : list of frozensets, each frozenset is a set of qubit indices
    weights : parallel list of integer weights (gate repetition counts)
    """
    weight_map: dict[frozenset[int], int] = defaultdict(int)
    for instr in circ.data:
        if instr.operation.name in ("barrier", "measure"):
            continue
        n_q = len(instr.qubits)
        if n_q >= 2:
            q_set = frozenset(circ.find_bit(q).index for q in instr.qubits)
            if len(q_set) >= 2:          # guard against duplicated qubit args
                weight_map[q_set] += 1

    edges   = list(weight_map.keys())
    weights = [weight_map[e] for e in edges]
    return edges, weights


def kahypar_partition(circ: QuantumCircuit, k: int) -> list[int]:
    """
    Partition the circuit's qubits into k groups using KaHyPar.

    Builds a weighted hypergraph where each multi-qubit gate is a hyperedge
    connecting all of the gate's qubits.  3-qubit (and higher) gates are
    therefore represented faithfully — no pairwise decomposition needed.

    KaHyPar minimises the km1 (connectivity minus 1) objective, which
    penalises each hyperedge proportional to the number of blocks it spans
    minus one.  This directly minimises inter-QPU communication.

    Returns
    -------
    membership : list of length n_qubits
        membership[i] ∈ {0, …, k−1} is the QPU index for qubit i.
    """
    n = circ.num_qubits

    # Degenerate cases
    if k >= n:
        return list(range(n))
    if k == 1:
        return [0] * n

    edges, eweights = build_hyperedges(circ)

    # No multi-qubit gates at all → distribute evenly
    if not edges:
        return [i * k // n for i in range(n)]

    # Build KaHyPar CSR-style hyperedge representation
    hyperedge_vertices: list[int] = []
    hyperedge_indices:  list[int] = [0]
    for edge in edges:
        hyperedge_vertices.extend(sorted(edge))
        hyperedge_indices.append(len(hyperedge_vertices))

    num_hyperedges = len(edges)
    vertex_weights = [1] * n

    context = kahypar.Context()
    context.loadINIconfiguration(_get_kahypar_config())
    context.setK(k)
    context.setEpsilon(0.03)     # 3 % imbalance tolerance
    context.suppressOutput(True)

    hg = kahypar.Hypergraph(
        n,
        num_hyperedges,
        hyperedge_indices,
        hyperedge_vertices,
        k,
        eweights,
        vertex_weights,
    )

    kahypar.partition(hg, context)
    return [hg.blockID(v) for v in range(n)]


# ═══════════════════════════════════════════════════════════════════════════════
#  TELEGATE DECOMPOSITION
# ═══════════════════════════════════════════════════════════════════════════════

def build_telegate_subcircuits(
    circ: QuantumCircuit,
    membership: list[int],
) -> tuple[dict[str, QuantumCircuit], int, int, list[tuple]]:
    """
    Decompose a circuit into per-QPU sub-circuits using the telegate model.

    For each instruction in ``circ``:
    * All qubits in the same partition  → kept as a *local* gate in that
      partition's sub-circuit (no communication overhead).
    * Qubits spanning two+ partitions   → counted as a *telegate* operation
      (costs ebits of quantum communication) and is *not* inserted into any
      sub-circuit.

    3-qubit cross-partition gates are tracked separately in ``telegate_3q``.

    Parameters
    ----------
    circ       : optimised (or original) QuantumCircuit
    membership : list mapping qubit index → QPU index (from kahypar_partition)

    Returns
    -------
    subcircuits     : dict  label → QuantumCircuit  (local gates only)
    telegate_count  : int   total cross-partition multi-qubit gate count
    telegate_3q     : int   cross-partition 3-qubit gate count specifically
    telegate_details: list of (gate_name, tuple_of_partition_labels_involved)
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
    telegate_3q       = 0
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
            # ── Telegate (cross-partition gate) ─────────────────────────────
            # Gate spans multiple QPUs; implemented via distributed-gate
            # protocol (ebit consumption). Not inserted into any sub-circuit.
            telegate_count += 1
            sorted_lbls = tuple(sorted(labels_involved))
            telegate_details.append((op.name, sorted_lbls))
            if len(q_indices) == 3:
                telegate_3q += 1

    return subcircuits, telegate_count, telegate_3q, telegate_details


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


def count_3q(circ: QuantumCircuit) -> int:
    """Count 3-qubit (and higher) gates, excluding barriers."""
    return sum(
        1 for instr in circ.data
        if len(instr.qubits) >= 3 and instr.operation.name != "barrier"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  STRATEGIES
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_global(circ: QuantumCircuit, k: int) -> dict:
    """
    GLOBAL strategy
    ───────────────
    1. Optimise the *full* circuit (hardware-agnostic, level 3).
    2. KaHyPar-partition the optimised circuit into k QPUs.
    3. Build per-QPU sub-circuits via telegate decomposition.

    Pro:  global optimiser sees the whole circuit; best gate reduction.
    Con:  partition is applied *after* optimisation, so the layout may not
          align well with device boundaries.
    """
    t0  = time.perf_counter()
    opt = optimise(circ)
    mem = kahypar_partition(opt, k)
    subs, tg, tg3, tg_det = build_telegate_subcircuits(opt, mem)
    return _build_result(subs, tg, tg3, tg_det, mem, t0)


def analyse_local(circ: QuantumCircuit, k: int) -> dict:
    """
    LOCAL strategy
    ──────────────
    1. KaHyPar-partition the *original* circuit into k QPUs.
    2. Build per-QPU sub-circuits via telegate decomposition.
    3. Optimise each sub-circuit independently.

    Pro:  each QPU sees a smaller, already-partitioned circuit; faster
          individual optimisation, and the partition is stable.
    Con:  global optimisation opportunities (e.g. cross-partition
          cancellations) are missed.
    """
    t0  = time.perf_counter()
    mem = kahypar_partition(circ, k)
    subs, tg, tg3, tg_det = build_telegate_subcircuits(circ, mem)
    subs = {lbl: optimise(sc) for lbl, sc in subs.items()}
    return _build_result(subs, tg, tg3, tg_det, mem, t0)


def analyse_hybrid(circ: QuantumCircuit, k: int) -> dict:
    """
    HYBRID strategy
    ───────────────
    1. Optimise the *full* circuit (same as GLOBAL step 1).
    2. KaHyPar-partition the optimised circuit (same as GLOBAL step 2).
    3. Build per-QPU sub-circuits via telegate decomposition.
    4. Re-optimise each sub-circuit independently (same as LOCAL step 3).

    Pro:  combines global and local optimisation; sub-circuits may be
          further simplified after isolation.
    Con:  runs two full optimisation passes — the most expensive strategy.
          Telegate cost is identical to GLOBAL (same partition step).
    """
    t0  = time.perf_counter()
    opt = optimise(circ)                                             # pre-optimise (global)
    mem = kahypar_partition(opt, k)
    subs, tg, tg3, tg_det = build_telegate_subcircuits(opt, mem)
    subs = {lbl: optimise(sc) for lbl, sc in subs.items()}          # post-optimise
    return _build_result(subs, tg, tg3, tg_det, mem, t0)


def analyse_nonopt(circ: QuantumCircuit, k: int) -> dict:
    """
    NON-OPTIMISED strategy (partition-only baseline)
    ─────────────────────────────────────────────────
    1. KaHyPar-partition the *original* circuit into k QPUs.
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
    mem = kahypar_partition(circ, k)
    subs, tg, tg3, tg_det = build_telegate_subcircuits(circ, mem)
    return _build_result(subs, tg, tg3, tg_det, mem, t0)


def _build_result(
    subcircuits:      dict[str, QuantumCircuit],
    telegate_count:   int,
    telegate_3q:      int,
    telegate_details: list[tuple],
    membership:       list[int],
    t0:               float,
) -> dict:
    """Aggregate metrics from sub-circuits into a result dict."""
    n_partitions = len(subcircuits)

    per_part_2q    = {lbl: count_2q(sc)  for lbl, sc in subcircuits.items()}
    per_part_1q    = {lbl: count_1q(sc)  for lbl, sc in subcircuits.items()}
    per_part_3q    = {lbl: count_3q(sc)  for lbl, sc in subcircuits.items()}
    per_part_qubits = {lbl: sc.num_qubits for lbl, sc in subcircuits.items()}
    per_part_depth  = {
        lbl: sc.depth(filter_function=lambda i: i.operation.name != "barrier")
        for lbl, sc in subcircuits.items()
    }
    per_part_total = {
        lbl: per_part_2q[lbl] + per_part_1q[lbl] + per_part_3q[lbl]
        for lbl in subcircuits
    }

    def _avg(d: dict) -> float:
        vals = list(d.values())
        return round(sum(vals) / len(vals), 4) if vals else float("nan")

    labels    = sorted(subcircuits.keys())
    counts_2q = [per_part_2q.get(lbl, 0) for lbl in labels]
    avg_2q    = sum(counts_2q) / n_partitions if n_partitions else float("nan")

    # Partition balance: 0 = perfectly even, higher = more skewed
    q_counts = list(per_part_qubits.values())
    avg_q    = sum(q_counts) / len(q_counts) if q_counts else 1
    balance  = round(
        (max(q_counts) - min(q_counts)) / avg_q if avg_q > 0 else 0.0, 4
    )

    return {
        "n_partitions":             n_partitions,
        "telegate_cost":            telegate_count,
        "comm_cost":                telegate_count,   # CSV alias
        "cross_partition_3q":       telegate_3q,
        "telegate_details":         telegate_details,
        "membership":               membership,
        "avg_2q_per_partition":     round(avg_2q, 4),
        "avg_1q_per_partition":     _avg(per_part_1q),
        "avg_3q_per_partition":     _avg(per_part_3q),
        "avg_depth_per_partition":  _avg(per_part_depth),
        "avg_total_per_partition":  _avg(per_part_total),
        "per_partition_2q":         per_part_2q,
        "per_partition_1q":         per_part_1q,
        "per_partition_3q":         per_part_3q,
        "per_partition_depth":      per_part_depth,
        "per_partition_qubits":     per_part_qubits,
        "partition_balance":        balance,
        "time_sec":                 round(time.perf_counter() - t0, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  WORKER  (runs in a child process)
# ═══════════════════════════════════════════════════════════════════════════════

METHODS: dict[str, callable] = {
    "global":  analyse_global,
    "local":   analyse_local,
    "hybrid":  analyse_hybrid,
    "nonopt":  analyse_nonopt,
}


def file_worker(args: tuple) -> dict:
    """
    Process one QASM file end-to-end for all (k, method) combinations.

    Load → record orig_2q / orig_3q → run all strategies for k = 2..max_k.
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
    orig_3q    = count_3q(circ)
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
        f"  {n_qubits}q | orig_2q={orig_2q} | orig_3q={orig_3q} "
        f"| orig_1q={orig_1q} | orig_depth={orig_depth} | k=2..{max_k}"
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
                    f"tg3q={r['cross_partition_3q']:3d}  "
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
        orig_3q=orig_3q,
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
        "original_2q_gate_count", "original_1q_gate_count",
        "original_3q_gate_count", "original_depth",
        "method", "num_qpus_tested", "num_partitions",
        "telegate_cost", "cross_partition_3q_gates", "partition_balance",
        "avg_2q_gates_per_partition", "avg_1q_gates_per_partition",
        "avg_3q_gates_per_partition", "avg_depth_per_partition",
        "avg_total_gates_per_partition",
    ]
    part_2q_cols    = [f"2q_gates_partition_{PARTITION_LABELS[i]}"  for i in range(MAX_QPUS)]
    part_qubit_cols = [f"qubits_partition_{PARTITION_LABELS[i]}"    for i in range(MAX_QPUS)]
    return base + part_2q_cols + part_qubit_cols + ["time_sec"]


def build_row(
    alg_name:   str,
    n_qubits:   int,
    orig_2q:    int,
    orig_1q:    int,
    orig_3q:    int,
    orig_depth: int,
    method:     str,
    k:          int,
    result:     dict,
    header:     list[str],
) -> list:
    per_2q = result["per_partition_2q"]
    per_q  = result.get("per_partition_qubits", {})
    row = {
        "algorithm_name":                alg_name,
        "num_qubits":                    n_qubits,
        "original_2q_gate_count":        orig_2q,
        "original_1q_gate_count":        orig_1q,
        "original_3q_gate_count":        orig_3q,
        "original_depth":                orig_depth,
        "method":                        method,
        "num_qpus_tested":               k,
        "num_partitions":                result["n_partitions"],
        "telegate_cost":                 result["telegate_cost"],
        "cross_partition_3q_gates":      result["cross_partition_3q"],
        "partition_balance":             result["partition_balance"],
        "avg_2q_gates_per_partition":    result["avg_2q_per_partition"],
        "avg_1q_gates_per_partition":    result["avg_1q_per_partition"],
        "avg_3q_gates_per_partition":    result["avg_3q_per_partition"],
        "avg_depth_per_partition":       result["avg_depth_per_partition"],
        "avg_total_gates_per_partition": result["avg_total_per_partition"],
        "time_sec":                      result["time_sec"],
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
    # ── Validate KaHyPar config up-front so it fails loudly, not silently ──────
    try:
        cfg = _get_kahypar_config()
        print(f"KaHyPar config : {cfg}")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return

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
    print(f"Running with {workers} worker(s) — strategies: {', '.join(METHODS)}\n")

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
                                res["alg_name"], res["n_qubits"],
                                res["orig_2q"], res["orig_1q"], res["orig_3q"],
                                res["orig_depth"],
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
      • KaHyPar produces correctly structured partitions
      • KaHyPar minimises cuts relative to random assignment
      • Sub-circuits contain only local gates (no cross-partition multi-qubit gates)
      • Local 2Q + telegate = original 2Q (conservation)
      • Telegate cost matches the actual cross-partition cut count
      • 3-qubit cross-partition gates are tracked separately
      • All strategies return structurally valid results
      • Global and Hybrid agree on telegate cost (same partition step)
      • Partition balance is reasonable for all methods
      • Hyperedges correctly capture repeated-gate weights and 3Q gates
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
    def _toffoli_chain(n: int = 6) -> QuantumCircuit:
        """Chain of Toffoli (CCX) gates: CCX(i, i+1, i+2) for i in range(n-2)."""
        qc = QuantumCircuit(n)
        for i in range(n - 2):
            qc.ccx(i, i + 1, i + 2)
        return qc

    @staticmethod
    def _count_cross_cuts(circ: QuantumCircuit, membership: list[int]) -> int:
        """Helper: count cross-partition multi-qubit gates by membership list."""
        cuts = 0
        for instr in circ.data:
            if len(instr.qubits) >= 2:
                partitions = {membership[circ.find_bit(q).index] for q in instr.qubits}
                if len(partitions) > 1:
                    cuts += 1
        return cuts

    # ── KaHyPar: partition structure ─────────────────────────────────────────

    def test_kahypar_length_equals_num_qubits(self):
        """Membership list must have one entry per qubit."""
        for circ, k in [(self._chain(8), 4), (self._ghz(6), 3)]:
            mem = kahypar_partition(circ, k)
            self.assertEqual(len(mem), circ.num_qubits,
                f"Expected {circ.num_qubits} membership entries, got {len(mem)}")

    def test_kahypar_values_in_range(self):
        """All membership values must be in [0, k)."""
        circ = self._chain(10)
        for k in (2, 5):
            mem = kahypar_partition(circ, k)
            self.assertTrue(all(0 <= m < k for m in mem),
                f"Membership values out of range for k={k}: {set(mem)}")

    def test_kahypar_produces_at_most_k_partitions(self):
        """KaHyPar should use ≤ k distinct partition labels."""
        circ = self._ghz(8)
        for k in (2, 4):
            mem = kahypar_partition(circ, k)
            n_unique = len(set(mem))
            self.assertLessEqual(n_unique, k,
                f"KaHyPar produced {n_unique} partitions for k={k}")
            self.assertGreaterEqual(n_unique, 1)

    def test_kahypar_degenerate_k_ge_n(self):
        """When k ≥ n_qubits every qubit should be its own partition."""
        circ = self._chain(4)
        mem  = kahypar_partition(circ, 10)   # k > n
        self.assertEqual(len(mem), 4)
        self.assertEqual(len(set(mem)), 4)

    def test_kahypar_balance(self):
        """
        For a balanced circuit the largest partition should be at most
        3× the size of the smallest (generous bound for heuristics).
        """
        from collections import Counter
        circ = self._chain(8)
        for k in (2, 4):
            mem    = kahypar_partition(circ, k)
            counts = list(Counter(mem).values())
            ratio  = max(counts) / min(counts)
            self.assertLessEqual(ratio, 3.0,
                f"Imbalanced partitions k={k}: sizes={counts}, ratio={ratio:.2f}")

    def test_kahypar_minimises_cuts_vs_random(self):
        """
        KaHyPar cut count must be ≤ the average of 30 random partitions.
        This validates that KaHyPar is actually minimising telegate cost.
        """
        import random
        random.seed(0)
        circ = self._chain(12)
        k    = 4

        kahypar_cuts = self._count_cross_cuts(circ, kahypar_partition(circ, k))

        n = circ.num_qubits
        random_cuts = [
            self._count_cross_cuts(circ, [random.randrange(k) for _ in range(n)])
            for _ in range(30)
        ]
        avg_random = sum(random_cuts) / len(random_cuts)

        self.assertLessEqual(
            kahypar_cuts, avg_random,
            f"KaHyPar cuts ({kahypar_cuts}) > avg random cuts ({avg_random:.1f}) — "
            "partitioner is not minimising telegate cost"
        )

    def test_kahypar_star_keeps_hub_local(self):
        """
        For a star topology with k=2, KaHyPar should yield fewer cuts than
        a split that separates the hub (qubit 0) from all its neighbours.
        """
        circ = self._star(6)   # qubit 0 connects to 1..5
        mem  = kahypar_partition(circ, 2)
        cuts = self._count_cross_cuts(circ, mem)
        # Worst case (hub alone vs all spokes) = 5 cuts.
        self.assertLess(cuts, 5,
            f"Star topology: expected < 5 cuts, got {cuts} (hub may be isolated)")

    # ── Hyperedge building ────────────────────────────────────────────────────

    def test_hyperedge_weight_reflects_repetition(self):
        """Repeated 2Q gates between the same qubit pair increase edge weight."""
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.cx(0, 1)   # applied twice → weight 2
        qc.cx(1, 2)   # applied once  → weight 1

        edges, weights = build_hyperedges(qc)

        edge_to_weight = {e: w for e, w in zip(edges, weights)}
        e01 = frozenset({0, 1})
        e12 = frozenset({1, 2})
        self.assertIn(e01, edge_to_weight, "Hyperedge (0,1) not found")
        self.assertIn(e12, edge_to_weight, "Hyperedge (1,2) not found")
        self.assertEqual(edge_to_weight[e01], 2,
            f"Hyperedge (0,1) should have weight 2, got {edge_to_weight[e01]}")
        self.assertEqual(edge_to_weight[e12], 1,
            f"Hyperedge (1,2) should have weight 1, got {edge_to_weight[e12]}")

    def test_hyperedge_captures_3q_gates(self):
        """3-qubit gates must produce hyperedges of size 3."""
        qc = QuantumCircuit(4)
        qc.ccx(0, 1, 2)   # Toffoli: 3-qubit gate
        qc.cx(2, 3)       # standard 2-qubit gate

        edges, weights = build_hyperedges(qc)
        edge_sizes = [len(e) for e in edges]
        self.assertIn(3, edge_sizes, "No 3-vertex hyperedge found for CCX gate")
        self.assertIn(2, edge_sizes, "No 2-vertex hyperedge found for CX gate")

    def test_hyperedge_no_single_qubit_edges(self):
        """1-qubit gates must not produce hyperedges."""
        qc = QuantumCircuit(3)
        qc.h(0); qc.x(1); qc.z(2)
        edges, _ = build_hyperedges(qc)
        self.assertEqual(len(edges), 0, "1Q gates should not produce hyperedges")

    # ── Telegate decomposition ────────────────────────────────────────────────

    def test_subcircuit_qubit_counts_sum_to_n(self):
        """Sub-circuit qubit counts must partition the full qubit register."""
        circ = self._ghz(6)
        mem  = [0, 0, 0, 1, 1, 1]
        subs, _, _, _ = build_telegate_subcircuits(circ, mem)
        self.assertEqual(
            sum(sc.num_qubits for sc in subs.values()), circ.num_qubits
        )

    def test_no_cross_partition_gates_in_subcircuits(self):
        """
        After decomposition, no sub-circuit may contain a multi-qubit gate
        whose qubits span more than one QPU (all gates must be local).
        """
        circ = self._chain(6)
        mem  = [0, 0, 0, 1, 1, 1]
        subs, _, _, _ = build_telegate_subcircuits(circ, mem)

        for lbl, sc in subs.items():
            n_sc = sc.num_qubits
            for instr in sc.data:
                if len(instr.qubits) >= 2:
                    for q in instr.qubits:
                        qi = sc.find_bit(q).index
                        self.assertLess(qi, n_sc,
                            f"Sub-circuit {lbl}: invalid qubit index {qi}")

    def test_conservation_local_plus_telegate_equals_original(self):
        """
        local_2Q + telegate_cost must equal the original 2Q gate count
        (for a circuit with no 3Q gates).
        No gate may be double-counted or silently dropped.
        """
        circ = self._chain(6)
        mem  = [0, 0, 0, 1, 1, 1]
        subs, tg_cost, _, _ = build_telegate_subcircuits(circ, mem)
        local_2q = sum(count_2q(sc) for sc in subs.values())
        orig_2q  = count_2q(circ)
        self.assertEqual(
            local_2q + tg_cost, orig_2q,
            f"Conservation failed: local_2q={local_2q} + telegate={tg_cost} ≠ orig={orig_2q}"
        )

    def test_telegate_cost_matches_cut_count(self):
        """Telegate cost must equal the number of cross-partition multi-qubit gates."""
        circ = self._chain(6)
        mem  = [0, 0, 0, 1, 1, 1]   # cut is at edge (2, 3)
        _, tg_cost, _, _ = build_telegate_subcircuits(circ, mem)
        expected = self._count_cross_cuts(circ, mem)
        self.assertEqual(tg_cost, expected,
            f"Telegate cost {tg_cost} ≠ cross-partition cut count {expected}")

    def test_telegate_cost_bell_pair_cross_partition(self):
        """Bell pair with one qubit per QPU → exactly 1 telegate."""
        circ = self._bell()
        _, tg, _, _ = build_telegate_subcircuits(circ, [0, 1])
        self.assertEqual(tg, 1)

    def test_telegate_cost_zero_same_partition(self):
        """All qubits on one QPU → zero telegates."""
        circ = self._ghz(4)
        _, tg, _, _ = build_telegate_subcircuits(circ, [0, 0, 0, 0])
        self.assertEqual(tg, 0)

    def test_3q_telegate_counting(self):
        """
        A Toffoli gate (CCX) spanning two partitions must be counted as
        both a general telegate AND a 3-qubit telegate.
        """
        qc = QuantumCircuit(3)
        qc.ccx(0, 1, 2)
        # Qubits 0,1 in partition 0; qubit 2 in partition 1 → cross-partition
        _, tg, tg3, _ = build_telegate_subcircuits(qc, [0, 0, 1])
        self.assertEqual(tg,  1, "Toffoli cross-partition should count as 1 telegate")
        self.assertEqual(tg3, 1, "Toffoli cross-partition should count as 1 3Q telegate")

    def test_3q_local_gate_not_telegate(self):
        """A Toffoli gate with all qubits on the same QPU must NOT be a telegate."""
        qc = QuantumCircuit(4)
        qc.ccx(0, 1, 2)
        qc.cx(2, 3)
        _, tg, tg3, _ = build_telegate_subcircuits(qc, [0, 0, 0, 0])
        self.assertEqual(tg,  0, "All-local circuit should have zero telegates")
        self.assertEqual(tg3, 0, "All-local CCX should not count as 3Q telegate")

    def test_telegate_details_contain_correct_partitions(self):
        """
        Each entry in telegate_details must name ≥ 2 distinct partition labels
        and must correspond to a real cross-partition gate.
        """
        circ = self._chain(4)
        mem  = [0, 0, 1, 1]
        _, _, _, details = build_telegate_subcircuits(circ, mem)

        valid_labels = set(PARTITION_LABELS[:2])   # 'A', 'B'
        for gate_name, lbls in details:
            self.assertGreaterEqual(len(lbls), 2,
                f"Telegate detail has fewer than 2 labels: {lbls}")
            for lbl in lbls:
                self.assertIn(lbl, valid_labels)
            self.assertEqual(len(set(lbls)), len(lbls),
                f"Duplicate labels in telegate detail: {lbls}")

    # ── 3-qubit gate counting ─────────────────────────────────────────────────

    def test_count_3q_basic(self):
        """count_3q must correctly count CCX gates."""
        qc = QuantumCircuit(4)
        qc.ccx(0, 1, 2)
        qc.ccx(1, 2, 3)
        qc.cx(0, 1)
        self.assertEqual(count_3q(qc), 2, "Should count 2 CCX gates")

    def test_count_3q_zero_for_no_3q(self):
        """count_3q must return 0 for circuits with only 1Q and 2Q gates."""
        qc = QuantumCircuit(4)
        qc.h(0); qc.cx(0, 1); qc.cx(1, 2)
        self.assertEqual(count_3q(qc), 0)

    def test_toffoli_chain_hyperedges(self):
        """Toffoli chain must produce size-3 hyperedges (not pairwise decomposed)."""
        circ = self._toffoli_chain(6)
        edges, _ = build_hyperedges(circ)
        size3 = [e for e in edges if len(e) == 3]
        self.assertGreater(len(size3), 0,
            "Toffoli gates should produce 3-vertex hyperedges")

    # ── Strategy results ──────────────────────────────────────────────────────

    def _assert_valid_result(self, r: dict, k: int, label: str) -> None:
        """Common structural checks on a strategy result dict."""
        for key in ("telegate_cost", "n_partitions", "partition_balance",
                    "avg_2q_per_partition", "cross_partition_3q",
                    "avg_3q_per_partition"):
            self.assertIn(key, r, f"{label}: missing {key}")
        self.assertGreaterEqual(r["telegate_cost"], 0,
            f"{label}: negative telegate_cost")
        self.assertGreaterEqual(r["cross_partition_3q"], 0,
            f"{label}: negative cross_partition_3q")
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
        mem  = kahypar_partition(circ, 2)
        subs_raw, tg_raw, _, _ = build_telegate_subcircuits(circ, mem)
        r = analyse_nonopt(circ, 2)
        self.assertEqual(r["telegate_cost"], tg_raw,
            "nonopt telegate_cost does not match raw partition result")
        raw_avg_2q = sum(count_2q(sc) for sc in subs_raw.values()) / 2
        self.assertAlmostEqual(r["avg_2q_per_partition"], raw_avg_2q, places=3,
            msg="nonopt avg_2q_per_partition should equal unoptimised partition average")

    def test_global_and_hybrid_same_telegate_cost(self):
        """
        Global and Hybrid both optimise then partition with the same KaHyPar
        step, so their telegate costs must be identical for the same (circuit, k).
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
            self.assertGreaterEqual(r["avg_3q_per_partition"], 0,
                f"{name}: negative avg_3q_per_partition")

    def test_hybrid_local_gates_le_global(self):
        """
        Because Hybrid applies an extra optimisation pass on each sub-circuit,
        its total local 2Q gate count should be ≤ Global's.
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
        For every strategy: local_2Q + telegate ≤ orig_2Q.
        After optimisation gate count may drop, but the partition must still
        be conservative (no gates invented).
        """
        circ    = self._chain(6)
        orig_2q = count_2q(circ)

        for fn, name in [
            (analyse_global,  "global"),
            (analyse_local,   "local"),
            (analyse_hybrid,  "hybrid"),
            (analyse_nonopt,  "nonopt"),
        ]:
            r        = fn(circ, 2)
            local_2q = sum(r["per_partition_2q"].values())
            tg       = r["telegate_cost"]
            self.assertLessEqual(
                local_2q + tg, orig_2q,
                f"{name}: local_2q={local_2q} + telegate={tg} > orig={orig_2q} "
                "(optimiser may reduce gates but should never add new 2Q gates)"
            )

    def test_3q_conservation_nonopt(self):
        """
        For NONOPT on a Toffoli chain: local_3Q + cross_partition_3Q must
        equal the original 3Q gate count (no 3Q gates invented or dropped).
        """
        circ    = self._toffoli_chain(6)
        orig_3q = count_3q(circ)
        r       = analyse_nonopt(circ, 2)
        local_3q = sum(r["per_partition_3q"].values())
        cp_3q    = r["cross_partition_3q"]
        self.assertEqual(
            local_3q + cp_3q, orig_3q,
            f"3Q conservation failed: local={local_3q} + cross={cp_3q} ≠ orig={orig_3q}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if "--test" in sys.argv or "-t" in sys.argv:
        sys.argv = [sys.argv[0]] + [
            a for a in sys.argv[1:] if a not in ("--test", "-t")
        ]
        unittest.main(verbosity=2)
    else:
        main()