import json

from math import log
from matplotlib.pyplot import bar, errorbar, show, hlines, axhline, barh, axvline, xlim
from qiskit_experiments.framework import AnalysisResult, ExperimentDecoder
from uncertainties.core import Variable


def plot_hop(control: dict, experiment: dict):
    c_value: Variable = control["value"]
    e_value: Variable = experiment["value"]
    x = ["Qiskit", "COGNAC"]
    y = [c_value.nominal_value, e_value.nominal_value]
    dev = [c_value.std_dev, e_value.std_dev]
    axvline((1 + log(2)) / 2)
    axvline(2 / 3)
    axvline(1 / 2)
    barh(x, y, xerr=dev)
    xlim((0.5, (1 + log(2)) / 2))
    show()


def main():
    with open("analysis.json") as fp:
        data: list[dict] = json.load(fp, cls=ExperimentDecoder)
        plot_hop(data[0], data[2])


if __name__ == "__main__":
    main()
