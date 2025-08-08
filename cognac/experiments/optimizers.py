import re
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from random import randint
from sqlite3 import Cursor
from tempfile import NamedTemporaryFile
from timeit import default_timer
from typing import Iterator
from uuid import uuid1
from warnings import warn

import bqskit
from bqskit.compiler import Compiler, BasePass
from pytket import Circuit, Qubit, OpType
from pytket.passes import SequencePass
from pytket.qasm import circuit_to_qasm, circuit_from_qasm
from qiskit import QuantumCircuit, transpile, qasm2
from qiskit.transpiler import PassManager

from cognac.optimize import OptimizeController
from device import IBMDevice


class Optimizer(ABC):

    @staticmethod
    def from_dict(config: dict):
        compiler = str(config["compiler"])
        match compiler:
            case "qiskit":
                tolerance = float(config.get("tolerance", 0))
                return QiskitOptimizer(tolerance)
            case "tket":
                level = int(config.get("level", 2))
                custom = bool(config.get("custom", False))
                return TKETOptimizer(level, custom)
            case "bqskit":
                level = int(config.get("level", 1))
                window = int(config.get("window", 3))
                tolerance = float(config.get("tolerance", 1e-8))
                return BQSKitOptimizer(level, window, tolerance)
            case "cognac":
                window = int(config.get("window", 5))
                batch = int(config.get("batch", 100_000_000))
                return CognacOptimizer(window, batch)
            case "combined":
                window = int(config.get("window", 5))
                cognac_first = bool(config.get("cognac first", False))
                return CombinedOptimizer(window, cognac_first)
            case _:
                raise NotImplementedError(compiler)

    @abstractmethod
    def __str__(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def optimize(self, circuit: Path, device: IBMDevice) -> tuple[Path, float]:
        raise NotImplementedError

    @abstractmethod
    def save_settings(self, cur: Cursor, record: int):
        raise NotImplementedError


@dataclass(frozen=True)
class QiskitOptimizer(Optimizer):
    tolerance: float

    def __str__(self) -> str:
        return "qiskit"

    def optimize(self, circuit: Path, device: IBMDevice) -> tuple[Path, float]:
        precompiled = QuantumCircuit.from_qasm_file(str(circuit))
        file = _result_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")
        start = default_timer()
        compiled = transpile(
            precompiled,
            device.qiskit,
            layout_method="trivial",
            routing_method="none",
            optimization_level=3,
            approximation_degree=1 - self.tolerance,
        )
        stop = default_timer()
        qasm2.dump(compiled, file)
        return file, stop - start

    def save_settings(self, cur: Cursor, record: int):
        cur.execute(
            "INSERT INTO qiskit_config (id, tolerance) VALUES (?, ?)",
            (record, self.tolerance),
        )


@dataclass(frozen=True)
class TKETOptimizer(Optimizer):
    level: int
    custom: bool

    def __str__(self) -> str:
        return "tket"

    def optimize(self, circuit_file: Path, device: IBMDevice) -> tuple[Path, float]:
        circuit = circuit_from_qasm(circuit_file)

        file = _result_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")

        if self.custom:
            workflow = self.custom_workflow(device)
        else:
            workflow = device.tket.default_compilation_pass(self.level)
        start = default_timer()
        workflow.apply(circuit)
        stop = default_timer()

        circuit_to_qasm(circuit, str(file))

        return file, stop - start

    def custom_workflow(self, device: IBMDevice) -> BasePass:
        workflow = device.tket.default_compilation_pass(self.level).to_dict()
        workflow["SequencePass"]["sequence"] = list(
            _process_passes(workflow["SequencePass"]["sequence"])
        )
        return SequencePass.from_dict(workflow)

    def save_settings(self, cur: Cursor, record: int):
        cur.execute(
            "INSERT INTO tket_config (id, level, custom) VALUES (?, ?, ?)",
            (record, self.level, self.custom),
        )


def _process_passes(passes: list[dict]) -> Iterator[dict]:
    for p in passes:
        run_twice = False
        for k, v in p.items():
            if k == "pass_class":
                assert v == "StandardPass"
                continue
            assert k == "StandardPass", k
            if v["name"] == "RemoveBarriers":
                break
            if v.get("label") == "lightsabrepass":
                break
            if "allow_swaps" in v:
                v["allow_swaps"] = False
            if v["name"] == "CliffordSimp":
                run_twice = True
        else:
            yield p
            if run_twice:
                yield p


def _only(iterable):
    (result,) = iterable
    return result


def _qubit_readout(circuit: Circuit) -> dict[Qubit, int]:
    existing = circuit.qubit_readout
    if existing and sorted(existing.values()) == list(range(len(existing))):
        return existing
    readout = {}
    duplicates = set()
    for cmd in circuit.get_commands():
        if cmd.op.type == OpType.Measure:
            (q,) = cmd.qubits
            (c,) = cmd.bits
            (ci,) = c.index
            if q in readout:
                warn(f"Duplicate readout: {q} -> {ci} and {q} -> {readout[q]}")
                duplicates.add(q)
            else:
                assert ci not in readout.values()
                readout[q] = ci
    for q in duplicates:
        del readout[q]
    return readout


@dataclass(frozen=True)
class CognacOptimizer(Optimizer):
    window: int
    batch: int

    def __str__(self):
        return "cognac"

    def optimize(self, circuit: Path, device: IBMDevice) -> tuple[Path, float]:
        precompiled = QuantumCircuit.from_qasm_file(str(circuit))
        stem = circuit.stem
        # TODO move this logic into the timed section
        size = len(set.union(*(set(ci.qubits) for ci in precompiled)))
        block = [
            b
            for i, b in enumerate(range(3, self.window + 1))
            if i == 0 or b <= int(size)
        ]
        file = _result_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            warn(f"Overwriting existing file {file}")
        with Compiler() as compiler:
            manager = PassManager(
                OptimizeController(
                    block,
                    self.batch,
                    randint(0, 1000000000),
                    device.model,
                    compiler,
                    target=device.qiskit.target,
                )
            )
            start = default_timer()
            compiled = manager.run(precompiled)
            stop = default_timer()
        qasm2.dump(compiled, file)
        return file, stop - start

    def save_settings(self, cur: Cursor, record: int):
        cur.execute(
            """
            INSERT INTO cognac_config (id, window, batch) VALUES (?, ?, ?)
            """,
            (record, self.window, self.batch),
        )


def init_cognac(device: IBMDevice):
    with Compiler() as compiler:
        manager = PassManager(
            OptimizeController(
                [3, 4, 5],
                100_000_000,
                0,
                device.model,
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
    level: int
    window: int
    tolerance: float

    def __str__(self):
        return "bqskit"

    def optimize(self, circuit: Path, device: IBMDevice) -> tuple[Path, float]:
        precompiled = bqskit.Circuit.from_file(str(circuit))
        file = _result_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        assert not file.exists()

        with Compiler() as compiler:
            start = default_timer()
            try:
                compiled = bqskit.compile(
                    precompiled,
                    model=device.model,
                    compiler=compiler,
                    synthesis_epsilon=self.tolerance,
                    optimization_level=self.level,
                )
            except RuntimeError:
                compiled = None
            stop = default_timer()

        if compiled:
            compiled.save(str(file))
        else:
            shutil.copyfile(circuit, file)
        return file, stop - start

    def save_settings(self, cur: Cursor, record: int):
        cur.execute(
            """
            INSERT INTO bqskit_config (id, level, window, tolerance) VALUES (?, ?, ?, ?)
            """,
            (record, self.level, self.window, self.tolerance),
        )


@dataclass(frozen=True)
class CombinedOptimizer(Optimizer):
    window: int
    cognac_first: bool

    def __str__(self) -> str:
        return "combined"

    def qiskit_manager(
        self, circuit: Path, device: IBMDevice, compiler: Compiler
    ) -> PassManager:
        precompiled = QuantumCircuit.from_qasm_file(str(circuit))
        # TODO move this logic into the timed section
        size = len(set.union(*(set(ci.qubits) for ci in precompiled)))
        block = [
            b
            for i, b in enumerate(range(3, self.window + 1))
            if i == 0 or b <= int(size)
        ]
        return PassManager(
            OptimizeController(
                block,
                100_000_000,
                randint(0, 1000000000),
                device.model,
                compiler,
                target=device.qiskit.target,
            )
        )

    def optimize(self, circuit: Path, device: IBMDevice) -> tuple[Path, float]:
        file = _result_file()
        file.parent.mkdir(parents=True, exist_ok=True)
        assert not file.exists()

        with Compiler() as compiler:
            manager = self.qiskit_manager(circuit, device, compiler)
            if self.cognac_first:
                start = default_timer()
                precompiled = QuantumCircuit.from_qasm_file(str(circuit))
                compiled = manager.run(precompiled)
                with NamedTemporaryFile(suffix=".qasm") as tmp:
                    qasm2.dump(compiled, Path(tmp.name))
                    transpiled = bqskit.Circuit.from_file(tmp.name)
                try:
                    compiled2 = bqskit.compile(
                        transpiled, model=device.model, compiler=compiler
                    )
                except RuntimeError as e:
                    print(e)
                    compiled2 = transpiled
                stop = default_timer()
                compiled2.save(str(file))
            else:
                precompiled = bqskit.Circuit.from_file(str(circuit))
                start = default_timer()
                try:
                    compiled = bqskit.compile(
                        precompiled,
                        model=device.model,
                        compiler=compiler,
                    )
                except RuntimeError as e:
                    print(e)
                    compiled = precompiled
                with NamedTemporaryFile(suffix=".qasm") as tmp:
                    compiled.save(tmp.name)
                    transpiled = QuantumCircuit.from_qasm_file(tmp.name)
                compiled2 = manager.run(transpiled)
                stop = default_timer()
                qasm2.dump(compiled2, file)
        return file, stop - start

    def save_settings(self, cur: Cursor, record: int):
        cur.execute(
            "INSERT INTO combined_config (id, window, cognac_first) VALUES (?, ?, ?)",
            (record, self.window, self.cognac_first),
        )


_pattern = re.compile(r"^([a-z0-9\-]+)(?:_\w+)?_mapped_(\w+)_\w+_\w+_(\d+)$")
_n_pattern = re.compile(r"\w+_(\d+)$")


def _result_file() -> Path:
    return Path("results", f"{uuid1()}.qasm")
