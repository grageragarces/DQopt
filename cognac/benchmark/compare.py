import random
import re
from argparse import ArgumentParser
from dataclasses import astuple
from pathlib import Path
from random import shuffle
from tempfile import NamedTemporaryFile
from types import NoneType
from typing import get_origin, Union, get_args
from warnings import warn

from qiskit import QuantumCircuit, transpile, qasm2
from qiskit.circuit import CircuitInstruction
from qiskit_ibm_runtime import QiskitRuntimeService

from database import Database
from metrics import circuit_stats
from optimizers import optimize, init_cognac


def main():
    parser = ArgumentParser()
    parser.add_argument("--device", default="ibm_washington")
    parser.add_argument("--number_of_qubits", type=int, default=10)
    parser.add_argument("--schedule_depth", action="store_true")
    parser.add_argument("--fidelity_check", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--data", default="data.csv")
    parser.add_argument("--optimizers", nargs="+", default=["none"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    random.seed(args.seed)

    data = Database(Path(args.data))
    compare(
        args.device,
        args.optimizers,
        args.number_of_qubits,
        args.schedule_depth,
        args.fidelity_check,
        args.repetitions,
        data,
    )


_pattern = re.compile(r"_(\d+)\.qasm")


def compare(
    device: str,
    optimizers: list[str],
    number_of_qubits: int,
    schedule_depth: bool,
    fidelity_check: int,
    repetitions: int,
    data: Database,
):
    if any(optimizer.startswith("cognac-") for optimizer in optimizers):
        init_cognac()
    if device.startswith("ibm_") and device != "ibm_washington":
        select = True
        service = QiskitRuntimeService("ibm_quantum")
        backend = service.backend(device)
        original_dir = Path("scale")
    else:
        select = False
        device_dir = Path("circuits", device)
        backend = None
        # assert device == "ibm_brisbane"  # FIXME
        original_dir = device_dir / "original"
    for i in range(repetitions):
        queues: list[list[Path]] = []
        for benchmark in original_dir.iterdir():
            if select:
                queues.append([benchmark])
            else:
                queue = []
                for file in benchmark.iterdir():
                    (n,) = _pattern.search(file.name).groups()
                    if (
                        int(n) <= number_of_qubits
                        and cx_count(file) <= number_of_qubits**2
                    ):
                        queue.append(file)
                print(len(queue), "circuits for benchmark", benchmark.name)
                if queue:
                    shuffle(queue)
                    queues.append(queue)
        shuffle(queues)
        while queues:
            queue: list[Path] = queues.pop(0)
            path: Path = queue.pop()
            if select:
                circuit = QuantumCircuit.from_qasm_file(str(path))
                # circuit.remove_final_measurements()
                transpiled = transpile(circuit, backend, seed_transpiler=i)
                # unblocked = transpiled.copy_empty_like()
                # for instruction in transpiled:
                #     if instruction.operation.name != "barrier":
                #         unblocked.append(instruction)
                mapped = Path("circuits", device, "mapped", path.name)
                mapped.parent.mkdir(parents=True, exist_ok=True)
                qasm2.dump(transpiled, mapped)
            else:
                mapped = path
            if queue:
                queues.append(queue)
            for optimizer in optimizers:
                stem = path.stem
                print(stem, device, optimizer, i, sep="\t", flush=True)
                (n,) = _pattern.search(path.name).groups()
                if int(n) <= fidelity_check:
                    target = mapped
                else:
                    target = None
                entry = data.get(stem, device, optimizer, i)
                update = False
                if entry:
                    if target and not entry.fidelity:
                        entry = circuit_stats(
                            Path(entry.file), entry.time, schedule_depth, target
                        )
                        update = True
                else:
                    result, time = optimize(mapped, device, optimizer, i)
                    entry = circuit_stats(result, time, schedule_depth, target)
                    update = True
                if update:
                    data[stem, device, optimizer, i] = entry
                print("", *astuple(entry), sep="\t", flush=True)


def cx_count(circuit: Path) -> int:
    with open(circuit) as f:
        return sum(line.startswith("cx ") or line.startswith("rxx(") for line in f)


# def optimize_cognac(circuit: Circuit, iteration: int, block: int) -> Entry:
#     precompiled = QuantumCircuit.from_qasm_file(str(circuit.path))
#     model = backend_to_model(FakeWashingtonV2())
#     optimizer = f"cognac-{block}"
#     file = Path(
#         "circuits",
#         circuit.device,
#         optimizer,
#         circuit.benchmark,
#         f"{iteration}-{circuit.path.name}",
#     )
#     file.parent.mkdir(parents=True, exist_ok=True)
#     if file.exists():
#         warn(f"Overwriting existing file {file}")
#     with Compiler() as compiler:
#         manager = PassManager(
#             OptimizeController([block], 100_000_000, iteration, model, compiler)
#         )
#         start = default_timer()
#         compiled = manager.run(precompiled)
#         stop = default_timer()
#     qasm2.dump(compiled, file)
#     stats = circuit_stats(circuit, file)
#     return Entry(
#         circuit.path.name, optimizer, iteration, str(file), stop - start, *stats
#     )
#
#
# def optimize_bqskit(circuit: Circuit, iteration: int, block: int) -> Entry:
#     precompiled = bqskit.Circuit.from_file(str(circuit.path))
#     model = backend_to_model(FakeWashingtonV2())
#     optimizer = f"bqskit-{block}"
#     file = Path(
#         "circuits",
#         circuit.device,
#         optimizer,
#         circuit.benchmark,
#         f"{iteration}-{circuit.path.name}",
#     )
#     file.parent.mkdir(parents=True, exist_ok=True)
#     if file.exists():
#         warn(f"Overwriting existing file {file}")
#     with Compiler() as compiler:
#         start = default_timer()
#         compiled, layout0, layout1 = bqskit.compile(
#             precompiled,
#             max_synthesis_size=block,
#             seed=iteration,
#             model=model,
#             compiler=compiler,
#             with_mapping=True,
#         )
#         stop = default_timer()
#         assert layout0 == layout1
#     compiled.save(str(file))
#     stats = circuit_stats(circuit, file)
#     return Entry(
#         circuit.path.name, optimizer, iteration, str(file), stop - start, *stats
#     )


# def circuit_stats(
#     circuit: Circuit, result: Path
# ) -> tuple[int, float, int, Optional[float]]:
#     compiled = QuantumCircuit.from_qasm_file(str(result))
#     count: dict = compiled.count_ops()
#     gates = count.get("rzz", 0) + count.get("cx", 0) + count.get("ecr", 0)
#     weighted = total_duration(compiled)
#     (depth,) = scheduled_depths([compiled])
#     return gates, weighted, depth, None


def parse_value(field: type, value: str):
    if get_origin(field) == Union:
        subtype, none = get_args(field)
        assert none is NoneType
        if value == "":
            return None
        return subtype(value)
    return field(value)


if __name__ == "__main__":
    main()
