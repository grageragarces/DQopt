#!/usr/bin/env python3
import argparse
import csv
import sys

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


def main(filename, cognac_window_size=4, customized_tket=False):
    with open(sys.argv[1]) as f:
        results = list(rows(f))
    original_bar(results)
    relative_scatter(results)
    relative_bar(results)


def rows(file, cognac_window_size=4, customized_tket=False):
    csv_reader = csv.reader(file)
    next(csv_reader)  # Skip header
    for row in csv_reader:
        benchmark = row[0]
        optimizer = row[1] if row[1] else None
        time = float(row[2]) if row[2] else None
        fidelity = float(row[3])
        window = int(row[4]) if row[4] else None
        if window and window != cognac_window_size:
            continue
        customized = bool(int(row[5])) if row[5] else None
        if customized is not None and customized != customized_tket:
            continue
        yield benchmark, optimizer, time, fidelity, window, customized


def original_bar(results: list[tuple]):
    benchmarks = [row[0] for row in results]
    optimizers = [row[1] if row[1] is not None else "unoptimized" for row in results]
    times = [row[2] for row in results]
    fidelities = [row[3] for row in results]

    # Get unique benchmarks and optimizers
    unique_benchmarks = list(set(benchmarks))
    unique_optimizers_fidelity = ["cognac", "bqskit", "qiskit", "tket", "unoptimized"]
    unique_optimizers_time = ["cognac", "bqskit", "qiskit", "tket"]

    # Create a dictionary to store data for each benchmark and optimizer
    data = {
        benchmark: {
            optimizer: {"time": 0, "fidelity": 0}
            for optimizer in unique_optimizers_fidelity
        }
        for benchmark in unique_benchmarks
    }

    # Populate the dictionary with the actual data
    for i in range(len(results)):
        benchmark = benchmarks[i]
        optimizer = optimizers[i]
        data[benchmark][optimizer]["time"] = times[i]
        data[benchmark][optimizer]["fidelity"] = fidelities[i]

    # Create a bar chart for fidelity
    fig, ax = plt.subplots(2, 1, figsize=(12, 10))

    # Set the bar width
    bar_width = 1 / 6

    # Set the positions of the bars on the x-axis
    r = np.arange(len(unique_benchmarks))

    # Create bars for each optimizer in the fidelity chart
    for i, optimizer in enumerate(unique_optimizers_fidelity):
        fidelities = [
            data[benchmark][optimizer]["fidelity"] for benchmark in unique_benchmarks
        ]
        ax[0].bar(
            r + i * bar_width,
            fidelities,
            color=plt.cm.tab10(i),
            width=bar_width,
            edgecolor="grey",
            label=optimizer,
        )

    # Create bars for each optimizer in the time chart (excluding "unoptimized")
    for i, optimizer in enumerate(unique_optimizers_time):
        times = [data[benchmark][optimizer]["time"] for benchmark in unique_benchmarks]
        ax[1].bar(
            r + i * bar_width,
            times,
            color=plt.cm.tab10(i),
            width=bar_width,
            edgecolor="grey",
            label=optimizer,
        )

    # Add labels and title for fidelity chart
    ax[0].set_xlabel("Benchmark", fontweight="bold")
    ax[0].set_ylabel("Fidelity", fontweight="bold")
    ax[0].set_title("Fidelity for Different Optimizers")
    ax[0].set_xticks(r + bar_width * 2)
    ax[0].set_xticklabels(unique_benchmarks, rotation=45, ha="right")
    ax[0].legend()

    # Add labels and title for time chart
    ax[1].set_xlabel("Benchmark", fontweight="bold")
    ax[1].set_ylabel("Time", fontweight="bold")
    ax[1].set_yscale("log")
    ax[1].set_title("Compilation Time for Different Optimizers")
    ax[1].set_xticks(r + bar_width * 1.5)
    ax[1].set_xticklabels(unique_benchmarks, rotation=45, ha="right")
    ax[1].legend()

    # Show the plot
    plt.tight_layout()
    plt.show()


def relative_scatter(results: list[tuple]):
    benchmarks = [row[0] for row in results]
    optimizers = [row[1] if row[1] is not None else "unoptimized" for row in results]
    times = [row[2] for row in results]
    fidelities = [row[3] for row in results]

    # Get unique benchmarks and optimizers
    unique_benchmarks = list(set(benchmarks))
    unique_optimizers = ["cognac", "bqskit", "qiskit", "tket"]

    # Create a dictionary to store data for each benchmark and optimizer
    data = {
        benchmark: {
            optimizer: {"time": 0, "fidelity": 0}
            for optimizer in unique_optimizers + ["unoptimized"]
        }
        for benchmark in unique_benchmarks
    }

    # Populate the dictionary with the actual data
    for i in range(len(results)):
        benchmark = benchmarks[i]
        optimizer = optimizers[i]
        data[benchmark][optimizer]["time"] = times[i]
        data[benchmark][optimizer]["fidelity"] = fidelities[i]

    # Calculate relative change in fidelity
    relative_changes = []
    for benchmark in unique_benchmarks:
        unoptimized_fidelity = data[benchmark]["unoptimized"]["fidelity"]
        for optimizer in unique_optimizers:
            optimized_fidelity = data[benchmark][optimizer]["fidelity"]
            relative_change = optimized_fidelity - unoptimized_fidelity
            relative_changes.append(
                (
                    benchmark,
                    optimizer,
                    data[benchmark][optimizer]["time"],
                    relative_change,
                )
            )

    # Extract data for plotting
    times = [row[2] for row in relative_changes]
    relative_fidelities = [row[3] for row in relative_changes]
    optimizers = [row[1] for row in relative_changes]

    # Create a scatter plot
    plt.figure(figsize=(10, 6))

    # Use a dictionary to map optimizers to colors
    optimizer_colors = {}
    unique_optimizers = set(optimizers)
    colors = plt.cm.get_cmap("Accent", len(unique_optimizers))

    for i, optimizer in enumerate(unique_optimizers):
        optimizer_colors[optimizer] = colors(i)

    # Plot each optimizer's data with a different color
    for optimizer in unique_optimizers:
        optimizer_times = [
            times[i] for i in range(len(times)) if optimizers[i] == optimizer
        ]
        optimizer_relative_fidelities = [
            relative_fidelities[i]
            for i in range(len(relative_fidelities))
            if optimizers[i] == optimizer
        ]
        plt.scatter(
            optimizer_times,
            optimizer_relative_fidelities,
            label=optimizer,
            color=optimizer_colors[optimizer],
        )

    # Set x-axis to log scale
    plt.xscale("log")

    # Apply the formatter to the y-axis
    plt.gca().yaxis.set_major_formatter(FuncFormatter(to_percent))

    # Add labels and legend
    plt.xlabel("Time")
    plt.ylabel("Relative Change in Fidelity")
    plt.title("Relative Change in Fidelity vs Time for Different Optimizers")
    plt.legend()
    plt.grid(True)

    # Show the plot
    plt.show()


def relative_bar(results: list[tuple]):
    # Extract data from results
    benchmarks = [row[0] for row in results]
    optimizers = [row[1] if row[1] is not None else "unoptimized" for row in results]
    times = [row[2] for row in results]
    fidelities = [row[3] for row in results]

    # Get unique benchmarks and optimizers
    unique_benchmarks = sorted(list(set(benchmarks)))
    unique_optimizers_fidelity = ["cognac", "bqskit", "qiskit", "tket", "unoptimized"]
    unique_optimizers_time = ["cognac", "bqskit", "qiskit", "tket"]

    # Create a dictionary to store data for each benchmark and optimizer
    data = {
        benchmark: {
            optimizer: {"time": 0, "fidelity": 0}
            for optimizer in unique_optimizers_fidelity
        }
        for benchmark in unique_benchmarks
    }

    # Populate the dictionary with the actual data
    for i in range(len(results)):
        benchmark = benchmarks[i]
        optimizer = optimizers[i]
        data[benchmark][optimizer]["time"] = times[i]
        data[benchmark][optimizer]["fidelity"] = fidelities[i]

    # Calculate relative change in fidelity
    relative_changes = {
        benchmark: {optimizer: 0 for optimizer in unique_optimizers_time}
        for benchmark in unique_benchmarks
    }
    for benchmark in unique_benchmarks:
        unoptimized_fidelity = data[benchmark]["unoptimized"]["fidelity"]
        for optimizer in unique_optimizers_time:
            optimized_fidelity = data[benchmark][optimizer]["fidelity"]
            relative_changes[benchmark][optimizer] = (
                optimized_fidelity - unoptimized_fidelity
            )

    # Create a bar chart for fidelity and relative change in fidelity
    fig, ax = plt.subplots(2, 1, figsize=(12, 10))

    # Set the bar width
    bar_width = 0.2

    # Set the positions of the bars on the x-axis
    r = np.arange(len(unique_benchmarks))

    # Create bars for each optimizer in the fidelity chart
    # for i, optimizer in enumerate(unique_optimizers_fidelity):
    #     fidelities = [data[benchmark][optimizer]['fidelity'] for benchmark in unique_benchmarks]
    #     ax[0].bar(r + i * bar_width, fidelities, color=plt.cm.tab10(i), width=bar_width, edgecolor='grey', label=optimizer)

    # Create bars for each optimizer in the time chart (excluding "unoptimized")
    for i, optimizer in enumerate(unique_optimizers_time):
        times = [data[benchmark][optimizer]["time"] for benchmark in unique_benchmarks]
        ax[0].bar(
            r + i * bar_width,
            times,
            color=plt.cm.tab10(i),
            width=bar_width,
            edgecolor="grey",
            label=optimizer,
        )

    # Create bars for each optimizer in the relative change in fidelity chart
    for i, optimizer in enumerate(unique_optimizers_time):
        rel_changes = [
            relative_changes[benchmark][optimizer] for benchmark in unique_benchmarks
        ]
        ax[1].bar(
            r + i * bar_width,
            rel_changes,
            color=plt.cm.tab10(i),
            width=bar_width,
            edgecolor="grey",
            label=optimizer,
        )

    # Add labels and title for time chart
    ax[0].set_xlabel("Benchmark", fontweight="bold")
    ax[0].set_ylabel("Time", fontweight="bold")
    ax[0].set_yscale("log")
    ax[0].set_title("Compilation Time for Different Optimizers")
    ax[0].set_xticks(r + bar_width * 1.5)
    ax[0].set_xticklabels(unique_benchmarks, rotation=45, ha="right")
    ax[0].legend()

    # Add labels and title for relative change in fidelity chart
    ax[1].set_xlabel("Benchmark", fontweight="bold")
    ax[1].set_ylabel("Relative Change in Fidelity", fontweight="bold")
    ax[1].set_title("Relative Change in Fidelity for Different Optimizers")
    ax[1].set_xticks(r + bar_width * 1.5)
    ax[1].set_xticklabels(unique_benchmarks, rotation=45, ha="right")
    ax[1].legend()

    # Apply the formatter to the y-axis
    ax[1].yaxis.set_major_formatter(FuncFormatter(to_percent))

    # Show the plot
    plt.tight_layout()
    plt.show()


# Define a function to format the y-axis labels as percentages
def to_percent(y, position):
    if y > 0:
        sign = "+"
    else:
        sign = ""
    return f"{sign}{y * 100:.0f}%"


def parse_args():
    parser = argparse.ArgumentParser(description="Process some integers.")
    parser.add_argument("filename", type=str, help="The CSV file to process")
    parser.add_argument(
        "--cognac_window_size",
        type=int,
        default=4,
        help="Cognac window size (default: 4)",
    )
    parser.add_argument(
        "--customized_tket", action="store_true", help="Flag to use customized tket"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.filename, args.cognac_window_size, args.customized_tket)
