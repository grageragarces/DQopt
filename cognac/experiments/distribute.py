from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import CouplingMap
from rustworkx import (
    PyGraph,
    is_connected,
    graph_all_pairs_dijkstra_path_lengths,
    PathLengthMapping,
)


def main():
    seed = np.random.default_rng(2024)
    circuit = QuantumCircuit.from_qasm_file(
        "benchmarks/qwalk-noancilla_mapped_rigetti_aspen_m3_tket_graph_8.qasm"
    )
    dag = circuit_to_dag(circuit)
    connections = set()
    for node in dag.op_nodes(include_directives=False):
        qubits = tuple(dag.find_bit(q).index for q in node.qargs)
        if len(qubits) > 1:
            connections.add(qubits)
    coupling = CouplingMap(list(connections))
    coupling.make_symmetric()
    graph = coupling.graph.to_undirected()
    subgraph = seed.choice(all_subsets(graph, 4))
    print(subgraph)
    sizes = sorted(len(s) for s in subs(dag, subgraph))
    truncated = sizes[-sizes[-1] :]
    print(truncated)


def bf_con_subgraph(k: int, graph: PyGraph) -> iter:
    for indices in combinations(graph.node_indices(), k):
        node_list = list(indices)
        if is_connected(graph.subgraph(node_list)):
            yield frozenset(graph[index] for index in node_list)


def lbf_con_subgraph(k: int, graph: PyGraph) -> iter:
    lengths = graph_all_pairs_dijkstra_path_lengths(graph, lambda _: 1.0)
    nodes = list(graph.nodes())
    for node in nodes:
        node_lengths: PathLengthMapping = lengths[node]
        neighbors = list(
            neighbor for neighbor in node_lengths if node_lengths[neighbor] <= k
        )
        neighbors.append(node)
        yield from bf_con_subgraph(k, graph.subgraph(neighbors))
        graph.remove_node(node)


def all_subsets(graph: PyGraph, size: int) -> list:
    for index in graph.node_indices():
        graph[index] = index
    groups = list(set(lbf_con_subgraph(size, graph)))
    return groups


def subs(dag: DAGCircuit, qubits: frozenset[int]):
    sub = set()
    for node in dag.topological_op_nodes():
        args: frozenset[int] = frozenset(dag.find_bit(q).index for q in node.qargs)
        if args <= qubits:
            sub.add(node)
        elif sub and args & qubits:
            yield frozenset(sub)
            sub.clear()
    if sub:
        yield frozenset(sub)


if __name__ == "__main__":
    main()
