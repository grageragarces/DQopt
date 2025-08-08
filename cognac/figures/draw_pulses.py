from collections import defaultdict
from math import pi

from matplotlib import rcParams
from matplotlib.font_manager import get_font_names
from matplotlib.gridspec import GridSpec
from matplotlib.pyplot import figure, show, savefig
from numpy import zeros, arange
from qiskit.providers import BackendV2
from qiskit.pulse import InstructionScheduleMap, Play, SymbolicPulse
from qiskit.pulse.transforms import block_to_schedule
from qiskit_ibm_provider import IBMProvider

from cognac.gates import add_re_gates


def main():
    provider = IBMProvider(instance="ibm-q-ornl/ornl/csc572")
    backend = provider.get_backend("ibm_kyiv")
    properties = backend.properties()
    assert isinstance(backend, BackendV2)
    add_re_gates(backend, properties)
    dt = backend.dt * 1e9
    schedules: InstructionScheduleMap = backend.instruction_schedule_map
    # duration = schedules.get("ecr", (113, 114)).duration
    # schedule = schedules.get("re", (113, 114), theta=pi / 8)
    schedule = schedules.get("ecr", (0, 1))
    # block = schedules.get("ecr", (10, 11), theta=pi / 8)
    duration = schedule.duration
    times = arange(duration) * dt
    plots = defaultdict(lambda: zeros(duration))
    for start, instruction in schedule.instructions:
        assert isinstance(instruction, Play)
        pulse = instruction.pulse
        assert isinstance(pulse, SymbolicPulse)
        waveform = pulse.get_waveform().samples.real
        end = start + instruction.duration
        plots[instruction.channel.name][start:end] = waveform

    gs = GridSpec(len(plots), 1)
    f = figure(figsize=(3, 3))
    # rcParams["font.family"] = "serif"
    rcParams["font.sans-serif"] = "Linux Biolinum O"
    rcParams["font.size"] = "8"

    first = None
    channels = len(plots)
    for i, channel in enumerate(sorted(plots)):
        if first:
            subplot = f.add_subplot(gs[i], sharex=first)
        else:
            subplot = f.add_subplot(gs[i])
            first = subplot
        # subplot.plot(times, plots[channel])
        subplot.fill_between(
            times,
            plots[channel],
            linestyle="-",
            facecolor=("white", 0.5),
            edgecolor="white",
        )
        subplot.set_ylabel(channel)
        # max_abs = max(abs(plots[channel]))
        y_min, y_max = subplot.get_ylim()
        max_abs = max(abs(y_min), abs(y_max))
        subplot.set_ylim([-max_abs, max_abs])
        subplot.tick_params(left=False, labelleft=False)
        subplot.spines["right"].set_color("none")
        if i == channels - 1:
            subplot.spines["top"].set_color("white")
            subplot.spines["top"].set_position("zero")
            subplot.tick_params(direction="in", top=True, bottom=False, colors="white")
            subplot.spines["bottom"].set_color("none")
            subplot.set_xlabel("time (ns)")
        else:
            subplot.spines["top"].set_color("none")
            subplot.spines["bottom"].set_color("white")
            subplot.spines["bottom"].set_position("zero")
            subplot.tick_params(labelbottom=False, colors="white")
        subplot.spines["left"].set_color("white")
        subplot.xaxis.label.set_color("white")
        subplot.yaxis.label.set_color("white")

    savefig("short-pulse.svg", pad_inches=0, bbox_inches="tight", transparent=True)
    # show()


if __name__ == "__main__":
    main()
