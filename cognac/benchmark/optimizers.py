import re
import shutil
import subprocess
from abc import abstractmethod, ABC
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from timeit import default_timer
from typing import Optional
from warnings import warn

import bqskit
from bqskit.compiler import Compiler, MachineModel
from bqskit.ir.gates import RZZGate, U3Gate, RZGate, SXGate, XGate, ECRGate
from pytket.extensions.qiskit import IBMQBackend
from pytket.qasm import circuit_from_qasm, circuit_to_qasm
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.transpiler import PassManager
from qiskit_ibm_runtime import QiskitRuntimeService, IBMBackend

from cognac.optimize import OptimizeController


class Optimizer(ABC):
    @staticmethod
    def from_str(name: str):
        split = name.split("-")
        if split[0] == "none":
            return NoOptimizer()
        if split[0] == "qiskit":
            return QiskitOptimizer()
        if split[0] == "tket":
            return TKetOptimizer()
        if split[0] == "cognac":
            block = tuple(int(c) for c in split[1])
            return CognacOptimizer(block)
        if split[0] == "bqskit":
            custom = split[1] == "custom"
            return BQSKitOptimizer(custom)
        if split[0] == "combined":
            block = tuple(int(c) for c in split[1])
            return CombinedOptimizer(block)
        if split[0] == "queso":
            return QuesoOptimizer(int(split[1]))
        raise NotImplementedError(name)

    @abstractmethod
    def __str__(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        raise NotImplementedError


def optimize(
    circuit: Path, device: str, optimizer: str, iteration: int
) -> tuple[Path, float]:
    return Optimizer.from_str(optimizer).optimize(circuit, device, iteration)


@dataclass(frozen=True)
class NoOptimizer(Optimizer):

    def __str__(self):
        return "none"

    def optimize(self, circuit: Path, device, iteration) -> tuple[Path, float]:
        return circuit, 0.0


def backend_to_model(backend: IBMBackend, custom: bool = True) -> bqskit.MachineModel:
    coupling_map = list({tuple(sorted(e)) for e in backend.coupling_map})
    if custom:
        gate_set = [U3Gate(), RZZGate()]
    else:
        gate_set = [RZGate(), SXGate(), XGate(), ECRGate()]
    return bqskit.MachineModel(backend.num_qubits, coupling_map, gate_set)


@dataclass(frozen=True)
class QiskitOptimizer(Optimizer):

    def __str__(self) -> str:
        return "qiskit"

    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        service = QiskitRuntimeService("ibm_quantum")
        backend = service.backend(device)
        epsilon = lowest_used_error(circuit, backend)
        assert epsilon < 1
        precompiled = QuantumCircuit.from_qasm_file(str(circuit))
        file = locate_file(circuit.stem, str(self), iteration, device)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")
        start = default_timer()
        compiled = transpile(
            precompiled,
            backend,
            ["u", "cx"],
            layout_method="trivial",
            routing_method="none",
            optimization_level=3,
            approximation_degree=1 - epsilon,
        )
        stop = default_timer()
        qasm2.dump(compiled, file)
        return file, stop - start


@dataclass(frozen=True)
class TKetOptimizer(Optimizer):

    def __str__(self) -> str:
        return f"tket"

    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        precompiled = circuit_from_qasm(circuit, maxwidth=50)
        service = QiskitRuntimeService("ibm_quantum")
        backend = IBMQBackend(device, service=service)
        file = locate_file(circuit.stem, str(self), iteration, device)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")

        start = default_timer()
        compiled = backend.get_compiled_circuit(precompiled)
        stop = default_timer()
        circuit_to_qasm(compiled, str(file), maxwidth=50)
        return file, stop - start

    # @staticmethod
    # def optimize_custom(
    #     circuit: pytket.Circuit, backend: IBMQBackend, iteration: int
    # ) -> tuple[bqskit.Circuit, float]:
    #     config: PulseBackendConfiguration = backend._backend.configuration()
    #     props: Optional[BackendProperties] = backend._backend.properties()
    #     backend_info = IBMQBackend._get_backend_info(config, props)
    #     primitive_gates = {OpType.U3, OpType.ZZPhase}
    #     supports_rz = OpType.Rz in primitive_gates
    #     passes = [
    #         FullPeepholeOptimise(False, OpType.TK2),
    #         NormaliseTK2(),
    #         DecomposeTK2(False),
    #     ]
    #     pass


@dataclass(frozen=True)
class CognacOptimizer(Optimizer):
    block: tuple[int, ...]

    def __str__(self):
        block = "".join(map(str, self.block))
        return f"cognac-{block}"

    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        precompiled = QuantumCircuit.from_qasm_file(str(circuit))
        service = QiskitRuntimeService(channel="ibm_quantum")
        backend = service.backend(device)
        model = backend_to_model(backend)
        target = backend.target
        stem = circuit.stem
        (size,) = _n_pattern.search(stem).groups()
        block = [b for i, b in enumerate(self.block) if i == 0 or b <= int(size)]
        file = locate_file(stem, str(self), iteration, device)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")
        with Compiler() as compiler:
            manager = PassManager(
                OptimizeController(
                    block, 100_000_000, iteration, model, compiler, target
                )
            )
            start = default_timer()
            compiled = manager.run(precompiled)
            stop = default_timer()
        qasm2.dump(compiled, file)
        return file, stop - start


def init_cognac():
    model = MachineModel(6)
    with Compiler() as compiler:
        manager = PassManager(
            OptimizeController(
                [3, 4, 5],
                100_000_000,
                0,
                model,
                compiler,
                None,
                1e-3,
            )
        )
        dummy = QuantumCircuit(6)
        dummy.cx(range(5), range(1, 6))
        manager.run(dummy)  # TODO account for tracing better


@dataclass(frozen=True)
class BQSKitOptimizer(Optimizer):
    custom: bool

    def __str__(self):
        custom = "custom" if self.custom else "default"
        return f"bqskit-{custom}"

    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        service = QiskitRuntimeService(channel="ibm_quantum")
        backend = service.backend(device)
        precompiled = bqskit.Circuit.from_file(str(circuit))
        stem = circuit.stem
        file = locate_file(stem, str(self), iteration, device)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")
        with Compiler() as compiler:
            epsilon = lowest_used_error(circuit, backend) if self.custom else 1e-8
            model = backend_to_model(backend, self.custom)

            start = default_timer()
            compiled = bqskit.compile(
                precompiled,
                seed=iteration,
                model=model,
                compiler=compiler,
                synthesis_epsilon=epsilon,
                # TODO consider changing level
            )
            stop = default_timer()

        compiled.save(str(file))
        return file, stop - start


@dataclass(frozen=True)
class CombinedOptimizer(Optimizer):
    block: tuple[int, ...]

    def __str__(self):
        block = "".join(map(str, self.block))
        return f"combined-{block}"

    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        precompiled = bqskit.Circuit.from_file(str(circuit))
        if device in {"ibm_brisbane", "ibm_sherbrooke", "ibm_nazca"}:
            service = QiskitRuntimeService(channel="ibm_quantum")
            backend = service.backend(device)
            model = backend_to_model(backend)
            target = backend.target
        elif device == "ionq_aria1":
            model = MachineModel(25, gate_set=[U3Gate(), RZZGate()])
            target = None
        else:
            raise ValueError(f"Unsupported device {device}")
        stem = circuit.stem
        file = locate_file(stem, str(self), iteration, device)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")
        with Compiler() as compiler:
            manager = PassManager(
                OptimizeController(
                    list(self.block),
                    100_000_000,
                    iteration,
                    model,
                    compiler,
                    target,
                )
            )
            start = default_timer()
            compiled, layout0, layout1 = bqskit.compile(
                precompiled,
                max_synthesis_size=3,
                synthesis_epsilon=1e-8,
                seed=iteration,
                model=model,
                compiler=compiler,
                with_mapping=True,
            )
            with NamedTemporaryFile(suffix=".qasm") as tmp:
                compiled.save(tmp.name)
                qis = QuantumCircuit.from_qasm_file(tmp.name)
            result = manager.run(qis)
            stop = default_timer()
            assert layout0 == layout1  # TODO?
        qasm2.dump(result, file)
        return file, stop - start


@dataclass(frozen=True)
class QuesoOptimizer(Optimizer):
    limit: int

    def __str__(self) -> str:
        return f"queso-{self.limit}"

    def optimize(
        self, circuit: Path, device: str, iteration: int
    ) -> tuple[Path, float]:
        file = locate_file(circuit.stem, str(self), iteration, device)
        output = file.parent
        with open("piped.out", "a") as piped:
            start = default_timer()
            subprocess.run(
                [
                    "/usr/bin/java",
                    "-cp",
                    "../../queso/target/QUESO-1.0-jar-with-dependencies.jar",
                    "Optimizer",
                    "-c",
                    str(circuit),
                    "-g",
                    "ibm",
                    "-r",
                    "../../queso/rules_q3_s4_ibm.txt",
                    "-sr",
                    "../../queso/rules_q3_s3_ibm_symb.txt",
                    # "ion",
                    # "-r",
                    # "../../queso/rules_q3_s3_ion.txt",
                    # "-sr",
                    # "../../queso/rules_q3_s3_ion_symb.txt",  # TODO make this portable
                    "-t",
                    str(self.limit),
                    "-opt",
                    "rz",
                    "-preserveMapping",
                    "-o",
                    str(output),
                ],
                stdout=piped,
            )
            stop = default_timer()
        if stop - start < self.limit:
            warn("Not using the full time")
        # assert stop - start >= limit
        transpiled = output / f"optimized__{circuit.name}"
        shutil.copyfile(transpiled, file)
        return transpiled, stop - start


# def circuit_stats(result: Path, time: float) -> Entry:
#     compiled = QuantumCircuit.from_qasm_file(str(result))
#     count: dict = compiled.count_ops()
#     gates = count.get("rzz", 0) + count.get("cx", 0) + count.get("ecr", 0)
#     weighted = total_duration(compiled)
#     (depth,) = scheduled_depths([compiled])
#     return Entry(str(result), time, gates, weighted, depth, None)


_pattern = re.compile(r"^([a-z0-9\-]+)(?:_\w+)?_mapped_(\w+)_\w+_\w+_(\d+)$")
_n_pattern = re.compile(r"\w+_(\d+)$")


def locate_file(stem: str, optimizer: str, iteration: int, device: str) -> Path:
    filename = f"{iteration}-{stem}.qasm"
    return Path("circuits", device, optimizer, filename)


def lowest_used_error(circuit: Path, backend: IBMBackend) -> Optional[float]:
    try:
        gate_props = backend.target["ecr"]
    except KeyError:
        gate_props = backend.target["cx"]
    c = QuantumCircuit.from_qasm_file(str(circuit))
    c.remove_final_measurements()
    result = 1
    for instruction in c:
        if len(instruction.qubits) == 2:
            q1, q2 = instruction.qubits
            result = min(
                result,
                gate_error(gate_props, c.find_bit(q1).index, c.find_bit(q2).index),
            )
    print(f"Lowest used error: {result}")
    return result


def gate_error(props: dict, c: int, t: int) -> float:
    p1 = props.get((c, t))
    e1 = p1.error if p1 else 1
    p2 = props.get((t, c))
    e2 = p2.error if p2 else 1
    return min(e1, e2)
