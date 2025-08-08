import unittest
from warnings import filterwarnings, simplefilter

from qiskit import transpile
from qiskit.circuit.library import QuantumVolume
from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins


class TestQiskitEntry:

    def test_list_stage(self):
        assert "cognac" in list_stage_plugins("optimization")

    # def test_qiskit_entry(self):
    #     circuit = QuantumVolume(5)
    #     transpile(
    #         circuit,
    #         optimization_method="shorter",
    #         seed_transpiler=2023,
    #     )


