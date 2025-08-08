import json
import platform
from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Cursor
from typing import Optional
from uuid import uuid1

from GPUtil import getGPUs, GPU
from bqskit.compiler import MachineModel
from bqskit.ext import model_from_backend
from bqskit.ir.gates import RZZGate
from psutil import cpu_freq, virtual_memory, cpu_count
from pytket.extensions.qiskit import IBMQBackend
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import IBMBackend, QiskitRuntimeService

from data import Platform, Database


@dataclass(frozen=True)
class IBMDevice:
    name: str
    bid: int
    tid: int
    did: int
    qiskit: IBMBackend
    tket: IBMQBackend
    simulator: AerSimulator
    model: MachineModel

    @classmethod
    def from_name(cls, database: Database, service: QiskitRuntimeService, name: str):
        qiskit = service.backend(name, use_fractional_gates=True)
        assert isinstance(qiskit, IBMBackend)
        tket = IBMQBackend(name, service=service, use_fractional_gates=True)
        simulator = AerSimulator.from_backend(qiskit)
        base_model = model_from_backend(qiskit)
        gates = set(base_model.gate_set)
        if "rzz" in qiskit.operation_names:
            gates.add(RZZGate())
        # TODO make configurable
        model = MachineModel(
            base_model.num_qudits, base_model.coupling_graph, gates, base_model.radixes
        )

        with database.connect() as cur:
            bid = backend_id(cur, Platform.IBM, name)
            tid = tket_id(cur, tket, bid)
            did = device_id(cur, bid, tid)

        return cls(name, bid, tid, did, qiskit, tket, simulator, model)


def backend_id(cur: Cursor, pform: Platform, name: str) -> int:
    cur.execute(
        """
        SELECT backend.id FROM backend JOIN platform ON backend.platform = platform.id
        WHERE platform.name = ? AND backend.name = ?
        """,
        (pform, name),
    )
    result = cur.fetchone()
    if result:
        return result[0]
    cur.execute(
        """
        INSERT INTO backend(platform, name)
        VALUES ((SELECT id FROM platform WHERE name = ?), ?)
        """,
        (pform, name),
    )
    return cur.lastrowid


def tket_id(cur: Cursor, backend: IBMQBackend, bid: int) -> int:
    info = backend.backend_info.to_dict()
    backends = Path("backends")
    backends.mkdir(exist_ok=True)
    cur.execute(
        "SELECT tket.id, info FROM tket WHERE backend = ? ORDER BY time DESC LIMIT 1",
        [bid],
    )
    result = cur.fetchone()
    if result:
        i, saved = result
        path = backends / saved
        with open(path) as f:
            comparison = json.load(f)
            if comparison == info:
                return i

    save = f"{uuid1()}.json"
    with open(backends / save, "w") as f:
        json.dump(info, f)
    cur.execute("INSERT INTO tket(backend, info) VALUES(?, ?)", (bid, save))
    return cur.lastrowid


def device_id(cur: Cursor, bid: int, tid: int) -> int:
    cur.execute(
        """
        INSERT INTO device (backend, tket) VALUES (?, ?)
        """,
        (bid, tid),
    )
    return cur.lastrowid


@dataclass(frozen=True)
class GPUDevice:
    name: str
    memory: int
    count: int

    @classmethod
    def from_gpu(cls, gpu: GPU, count: int):
        return cls(gpu.name, gpu.memoryTotal, count)

    def save(self, cur: Cursor) -> int:
        cur.execute(
            "INSERT INTO gpu(name, memory, count) VALUES (?, ?, ?)",
            (self.name, self.memory, self.count),
        )
        return cur.lastrowid


@dataclass(frozen=True)
class ClassicalDevice:
    os: str
    node: str
    arch: str
    cores: int
    freq: float
    memory: int
    gpu: Optional[GPUDevice]

    @classmethod
    def current(cls):
        uname = platform.uname()
        os = uname.system
        node = uname.node
        arch = uname.processor
        cores = cpu_count(False)
        freq = cpu_freq().max
        memory = virtual_memory().total
        gpus = getGPUs()
        assert len(set(gpus)) <= 1
        if gpus:
            gpu = GPUDevice.from_gpu(gpus[0], len(gpus))
        else:
            gpu = None
        return cls(os, node, arch, cores, freq, memory, gpu)

    def save(self, cur: Cursor) -> int:
        gpu = self.gpu
        if gpu:
            gpu_id = gpu.save(cur)
        else:
            gpu_id = None
        cur.execute(
            """
            INSERT INTO classical(os, node, arch, cores, freq, memory, gpu)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (self.os, self.node, self.arch, self.cores, self.freq, self.memory, gpu_id),
        )
        return cur.lastrowid
