"""
analysis_paper.py
=================
Generates publication-ready SVGs for the paper, sized for a single IEEE column
(3.5 × 2.4 inches) with fonts legible at that scale.

Output goes to ./figures_paper/ — swap the figure path in the LaTeX to use these.

Usage:
    .venv/bin/python analysis_paper.py [results_telegate.csv]
"""

from __future__ import annotations

import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Okabe-Ito palette (colourblind-safe) ────────────────────────────────────
LOCAL_COL  = "#0072B2"
GLOBAL_COL = "#E69F00"
HYBRID_COL = "#CC79A7"
NONOPT_COL = "#009E73"

# ── Paper-mode sizing (one IEEE column = 3.5 inches) ────────────────────────
FIG_W      = 3.5    # inches
FIG_H      = 2.4    # inches
FONT_LABEL = 9      # axis labels
FONT_TICK  = 8      # tick labels
FONT_LEG   = 7.5    # legend
LINE_W     = 1.4
MARKER_SZ  = 4
FIG_DPI    = 300

METHOD_STYLE: dict[str, tuple] = {
    "local":  (LOCAL_COL,  "o", "Local"),
    "global": (GLOBAL_COL, "s", "Global"),
    "hybrid": (HYBRID_COL, "^", "Hybrid"),
    "nonopt": (NONOPT_COL, "D", "Non-optimised"),
}


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD
# ═══════════════════════════════════════════════════════════════════════════════

def load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["total_2q_after"]      = df["avg_2q_gates_per_partition"] * df["num_partitions"]
    df["gate_reduction"]      = df["original_2q_gate_count"] - df["total_2q_after"]
    df["gate_reduction_frac"] = np.where(
        df["original_2q_gate_count"] > 0,
        df["gate_reduction"] / df["original_2q_gate_count"],
        np.nan,
    )
    if "avg_1q_gates_per_partition" in df.columns:
        df["total_1q_after"] = df["avg_1q_gates_per_partition"] * df["num_partitions"]
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _save(fig: plt.Figure, name: str, out_dir: pathlib.Path) -> None:
    path = out_dir / name
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def _style_ax(ax: plt.Axes, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_xlabel(xlabel, fontsize=FONT_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONT_LABEL)
    ax.tick_params(labelsize=FONT_TICK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_facecolor("none")


def _legend_handles(methods: list[str]) -> list[Line2D]:
    return [
        Line2D([0], [0],
               color=METHOD_STYLE[m][0],
               marker=METHOD_STYLE[m][1],
               linewidth=LINE_W, markersize=MARKER_SZ,
               label=METHOD_STYLE[m][2])
        for m in methods
    ]



# ═══════════════════════════════════════════════════════════════════════════════
#  GENERIC LINE PLOT: mean metric vs circuit size
# ═══════════════════════════════════════════════════════════════════════════════

def _line_plot(
    df:       pd.DataFrame,
    out_dir:  pathlib.Path,
    y_col:    str,
    y_label:  str,
    filename: str,
    methods:  list[str],
    nonopt_dashed: bool = False,   # draw nonopt as dashed baseline
    legend_loc: str = "upper left",
) -> None:
    if y_col not in df.columns:
        print(f"  [SKIP] '{y_col}' not found — skipping {filename}")
        return

    all_methods = list(dict.fromkeys(methods + (["nonopt"] if nonopt_dashed else [])))
    grp = (
        df[df["method"].isin(all_methods)]
        .groupby(["num_qubits", "method"])[y_col]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    for m in methods:
        if nonopt_dashed and m == "nonopt":
            continue
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        ax.plot(sub["num_qubits"], sub[y_col],
                color=col, marker=marker,
                linewidth=LINE_W, markersize=MARKER_SZ, label=lbl)

    legend_handles = _legend_handles([m for m in methods if not (nonopt_dashed and m == "nonopt")])

    if nonopt_dashed:
        ncol, nmarker, nlbl = METHOD_STYLE["nonopt"]
        sub_no = grp[grp["method"] == "nonopt"].sort_values("num_qubits")
        if not sub_no.empty:
            ax.plot(sub_no["num_qubits"], sub_no[y_col],
                    color=ncol, marker=nmarker, linestyle="--",
                    linewidth=LINE_W, markersize=MARKER_SZ - 1,
                    label=f"{nlbl} (baseline)")
        legend_handles.append(
            Line2D([0], [0], color=ncol, linestyle="--",
                   linewidth=LINE_W, marker=nmarker,
                   markersize=MARKER_SZ - 1, label=f"{nlbl} (baseline)")
        )

    _style_ax(ax, xlabel="Circuit size (qubits)", ylabel=y_label)
    ax.legend(handles=legend_handles, fontsize=FONT_LEG, frameon=False,
              loc=legend_loc, handlelength=1.8, handletextpad=0.4)
    fig.tight_layout()
    _save(fig, filename, out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  COMMUNICATION COST
# ═══════════════════════════════════════════════════════════════════════════════

def _comm_plot(
    df:       pd.DataFrame,
    out_dir:  pathlib.Path,
    methods:  list[str],
    filename: str,
) -> None:
    grp = (
        df[df["method"].isin(methods)]
        .groupby(["num_qubits", "method"])["telegate_cost"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    for m in methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        ax.plot(sub["num_qubits"], sub["telegate_cost"],
                color=col, marker=marker,
                linewidth=LINE_W, markersize=MARKER_SZ, label=lbl)

    _style_ax(ax, xlabel="Circuit size (qubits)", ylabel="Com. cost (telegates)")
    ax.legend(handles=_legend_handles(methods), fontsize=FONT_LEG, frameon=False,
              loc="upper left", handlelength=1.8, handletextpad=0.4)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    _save(fig, filename, out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  RUNTIME
# ═══════════════════════════════════════════════════════════════════════════════

def _time_plot(
    df:       pd.DataFrame,
    out_dir:  pathlib.Path,
    methods:  list[str],
    filename: str,
    log_y:    bool = False,
) -> None:
    if "time_sec" not in df.columns:
        print(f"  [SKIP] 'time_sec' not found — skipping {filename}")
        return

    grp = (
        df[df["method"].isin(methods)]
        .groupby(["num_qubits", "method"])["time_sec"]
        .agg(median="median",
             p25=lambda s: s.quantile(0.25),
             p75=lambda s: s.quantile(0.75))
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    for m in methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        if sub.empty:
            continue
        xs = sub["num_qubits"].values
        ax.plot(xs, sub["median"].values,
                color=col, marker=marker,
                linewidth=LINE_W, markersize=MARKER_SZ, label=lbl, zorder=3)
        ax.fill_between(xs, sub["p25"].values, sub["p75"].values,
                        color=col, alpha=0.12, linewidth=0, zorder=2)

    _style_ax(ax,
              xlabel="Circuit size (qubits)",
              ylabel="Time (s)" + (" — log scale" if log_y else ""))
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3g}s"))
    else:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.2g}s"))

    ax.legend(handles=_legend_handles(methods), fontsize=FONT_LEG, frameon=False,
              loc="upper left", handlelength=1.8, handletextpad=0.4)
    fig.tight_layout()
    _save(fig, filename, out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT — only the figures referenced in main.tex
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results_telegate.csv"
    out_dir  = pathlib.Path("figures_paper")
    out_dir.mkdir(exist_ok=True)

    print(f"Loading {csv_path} …")
    df = load(csv_path)
    print(f"  {len(df)} rows | methods: {sorted(df['method'].unique())}")

    print("\nGenerating paper figures …")

    # ── Computational metrics (Fig 1 in paper) ───────────────────────────────
    for y_col, y_label, stem in [
        ("avg_depth_per_partition",      "Circuit depth",   "fig1c_avg_depth"),
        ("avg_2q_gates_per_partition",   "2Q gates",        "fig1_avg_2q"),
        ("avg_1q_gates_per_partition",   "1Q gates",        "fig1b_avg_1q"),
        ("avg_3q_gates_per_partition",   "3Q gates",        "fig1d_avg_3q"),
    ]:
        loc = "upper right" if stem in ("fig1c_avg_depth", "fig1d_avg_3q") else "upper left"
        _line_plot(df, out_dir, y_col, y_label,
                   f"{stem}.pdf",     methods=["local", "global"], legend_loc=loc)
        _line_plot(df, out_dir, y_col, y_label,
                   f"{stem}_all.pdf", methods=["local", "global", "hybrid", "nonopt"], legend_loc=loc)

    # ── Communication cost (Fig 2 in paper) ──────────────────────────────────
    _comm_plot(df, out_dir, ["local", "global"],                     "fig2_comm_cost.pdf")
    _comm_plot(df, out_dir, ["local", "global", "hybrid", "nonopt"], "fig2_comm_cost_all.pdf")

    # ── Runtime (Fig 4 / table context) ──────────────────────────────────────
    all_methods = [m for m in ["local", "global", "hybrid", "nonopt"]
                   if m in df["method"].unique()]
    _time_plot(df, out_dir, all_methods, "fig4_time_vs_size.pdf",     log_y=False)
    _time_plot(df, out_dir, all_methods, "fig4_time_vs_size_log.pdf", log_y=True)

    print(f"\nDone — figures written to ./{out_dir}/")
    print("In LaTeX, change ../figures/ → ../figures_paper/ and use width=\\columnwidth.")


if __name__ == "__main__":
    main()