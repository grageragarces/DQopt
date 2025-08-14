
# On the Interplay Between Optimisation and Partitioning in Distributed Quantum Circuit Compilation

## Benchmarks available to us 

Shor 9,15
Quantum Approximation Optimization Algorithm (QAOA) 3-16
Grover's (v-chain) 2-17
Portfolio Optimization with VQE 3-17
Quantum Walk (v-chain) 3-31 
Quantum Fourier Transformation (QFT) 2-100
Deutsch-Jozsa 2-100

Let's start with one qasm file: dj_indep_qiskit_20.qasm

## Optimizer

Cognac
Note: Cognac partitions the circuits greedly in the teledata regime to be trackatble
it's partitioning technique is: https://bqskit.readthedocs.io/en/latest/source/autogen/bqskit.passes.QuickPartitioner.html - forms partitions in the circuit by iterating over the operations in a topological order and binning them into blocks
Smaller windows lead to better results for it
-> this is why the title of the interplay
Our partition would be a telegate partition 

## Partitioner

Telegate qiskit out of the box: addon_cutting
performs well and would do the job

## Virtual environment setup notes 

cd cognac
tox -e py310
source .tox/py310/bin/activate
pip install -e . --use-pep517

