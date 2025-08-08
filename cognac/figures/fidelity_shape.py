from matplotlib import rcParams
from matplotlib.pyplot import plot, show
from numpy import linspace, pi

from cognac.error_function import FidelityFunction, CompromiseError


import numpy as np
import matplotlib.pyplot as plt


def multiple_formatter(denominator=2, number=np.pi, latex="\\pi"):
    def gcd(a, b):
        while b:
            a, b = b, a % b
        return a

    def _multiple_formatter(x, pos):
        den = denominator
        num = int(np.rint(den * x / number))
        com = gcd(num, den)
        (num, den) = (int(num / com), int(den / com))
        if den == 1:
            if num == 0:
                return r"$0$"
            if num == 1:
                return r"$%s$" % latex
            elif num == -1:
                return r"$-%s$" % latex
            else:
                return r"$%s%s$" % (num, latex)
        else:
            if num == 1:
                return r"$\frac{%s}{%s}$" % (latex, den)
            elif num == -1:
                return r"$\frac{-%s}{%s}$" % (latex, den)
            else:
                return r"$\frac{%s%s}{%s}$" % (num, latex, den)

    return _multiple_formatter


class Multiple:
    def __init__(self, denominator=2, number=np.pi, latex="\\pi"):
        self.denominator = denominator
        self.number = number
        self.latex = latex

    def locator(self):
        return plt.MultipleLocator(self.number / self.denominator)

    def formatter(self):
        return plt.FuncFormatter(
            multiple_formatter(self.denominator, self.number, self.latex)
        )


def main():
    theta = linspace(0, pi / 2, 1000)

    auc = theta * 2 / pi
    auc[(theta >= pi) & (theta <= 3 * pi / 2)] -= 2
    inverted = (theta > pi / 2) & (theta < pi)
    auc[inverted] = 2 - auc[inverted]
    last = theta > 3 * pi / 2
    auc[last] = 4 - auc[last]

    # fidelity = FidelityFunction(0.2, 2, CompromiseError())
    error = CompromiseError()(auc)

    rcParams["font.sans-serif"] = "Linux Biolinum O"
    rcParams["font.size"] = "8"
    f = plt.figure(figsize=(3 + 1 / 3, 1))
    # plot(theta, auc)
    plot(theta, error, color="black")
    ax = plt.gca()
    major = Multiple(12, pi, r"\pi")
    ax.xaxis.set_major_locator(major.locator())
    ax.xaxis.set_major_formatter(major.formatter())
    plt.xlabel(r"$\theta$")
    plt.ylabel(r"$\xi(\theta)$")
    plt.savefig("xi.pdf", pad_inches=0, bbox_inches="tight")
    # show()


if __name__ == "__main__":
    main()
