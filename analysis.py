"""
analysis.py
===========
Reads results_telegate.csv (from main.py) and writes SVG figures into ./figures/.

Figures produced
────────────────
2Q gates (avg ) vs circuit size:
  fig1_avg_2q.svg                — local + global
  fig1_avg_2q_hybrid.svg         — local + global + hybrid
  fig1_avg_2q_all.svg            — local + global + hybrid + nonopt
  fig1_avg_2q_with_orig.svg      — local + global + non-optimised baseline (dashed)

1Q gates (avg ) vs circuit size:
  fig1b_avg_1q.svg               — local + global
  fig1b_avg_1q_hybrid.svg        — local + global + hybrid
  fig1b_avg_1q_all.svg           — local + global + hybrid + nonopt
  fig1b_avg_1q_with_orig.svg     — local + global + non-optimised baseline (dashed)

Circuit depth (avg ) vs circuit size:
  fig1c_avg_depth.svg            — local + global
  fig1c_avg_depth_hybrid.svg     — local + global + hybrid
  fig1c_avg_depth_all.svg        — local + global + hybrid + nonopt
  fig1c_avg_depth_with_orig.svg  — local + global + non-optimised baseline (dashed)

Communication cost vs circuit size:
  fig2_comm_cost.svg             — local + global
  fig2_comm_cost_hybrid.svg      — local + global + hybrid
  fig2_comm_cost_all.svg         — local + global + hybrid + nonopt

Gate-reduction vs Com. cost (scatter):
  fig3_gate_reduction_vs_comm.svg        — local + global
  fig3_gate_reduction_vs_comm_hybrid.svg — local + global + hybrid
  fig3_gate_reduction_vs_comm_all.svg    — local + global + hybrid + nonopt

Driver % figures (partial-R² stacked bars):
  fig_drivers_comm_cost_pct.svg    — % contribution of each factor → telegate cost
  fig_drivers_computation_pct.svg  — % contribution of each factor → 2Q gate reduction

Execution time vs circuit size:
  fig4_time_vs_size.svg            — absolute time (linear Y) for all methods
  fig4_time_vs_size_log.svg        — absolute time (log Y) — reveals order-of-magnitude gaps
  fig4_time_overhead.svg           — method time normalised to non-optimised baseline (×)

Non-optimised baseline
──────────────────────
The "nonopt" method (added to main.py) applies KaHyPar partitioning to the
original circuit with *no* optimisation.  Its avg_2q/1q/depth metrics sit on
the same per-partition scale as local/global/hybrid, making the benefit of
optimisation directly visible.  The old full-circuit original_2q_gate_count
reference has been replaced by this per-partition baseline in all *_with_orig
figures.

Usage:
  python analysis.py [results_telegate.csv]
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

# ── Palette (Okabe-Ito — colourblind-safe for deuteranopia, protanopia, tritanopia)
# ── Reference: https://jfly.uni-koeln.de/color/ ────────────────────────────────
LOCAL_COL   = "#0072B2"   # blue
GLOBAL_COL  = "#E69F00"   # orange
HYBRID_COL  = "#CC79A7"   # rose / pink-purple
NONOPT_COL  = "#009E73"   # bluish-green  (partition-only baseline)
ORIG_COL    = "#999999"   # grey          (legacy full-circuit reference, kept for compatibility)
GRID_ALPHA  = 0.22
# FONT_TITLE  = 13
FONT_LABEL  = 30
FONT_TICK   = 25
FIG_DPI     = 200

# method → (colour, marker, display label)
METHOD_STYLE: dict[str, tuple] = {
    "local":   (LOCAL_COL,  "o", "Local"),
    "global":  (GLOBAL_COL, "s", "Global"),
    "hybrid":  (HYBRID_COL, "^", "Hybrid"),
    "nonopt":  (NONOPT_COL, "D", "Non-optimised"),
}

# colours for driver bars — Okabe-Ito extended (6 distinct colourblind-safe hues)
DRIVER_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#56B4E9", "#F0E442", "#CC79A7"]

# 12-colour qualitative palette — Paul Tol's "Bright" (colourblind-safe)
# Reference: https://personal.sron.nl/~pault/
ALG_PALETTE = [
    "#4477AA","#EE6677","#228833","#CCBB44",
    "#66CCEE","#AA3377","#BBBBBB","#000000",
    "#88CCEE","#CC6677","#DDCC77","#117733",
]


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD & ENRICH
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

    df["alg_short"] = (
        df["algorithm_name"]
        .str.replace(r"_indep_qiskit$", "", regex=True)
        .str.replace(r"_indep$",        "", regex=True)
        .str.replace("_", "-")
    )

    if "avg_1q_gates_per_partition" in df.columns:
        df["total_1q_after"] = df["avg_1q_gates_per_partition"] * df["num_partitions"]
    if "avg_total_gates_per_partition" in df.columns:
        df["total_gates_after"] = df["avg_total_gates_per_partition"] * df["num_partitions"]

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _save(fig, name: str, out_dir: pathlib.Path) -> None:
    path = out_dir / name
    fig.savefig(path, format="svg", bbox_inches="tight", dpi=FIG_DPI)
    plt.close(fig)
    print(f"  saved {path}")


def _style_ax(ax, xlabel="", ylabel="", ) -> None: # title="") -> None:
    ax.set_xlabel(xlabel, fontsize=FONT_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONT_LABEL)
    # ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold")
    ax.tick_params(labelsize=FONT_TICK)
    # ax.grid(True, alpha=GRID_ALPHA, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_facecolor("none")


def _method_legend(methods: list[str]) -> list[Line2D]:
    return [
        Line2D([0], [0],
               color=METHOD_STYLE[m][0],
               marker=METHOD_STYLE[m][1],
               linewidth=2, markersize=6,
               label=METHOD_STYLE[m][2])
        for m in methods
    ]


# ═══════════════════════════════════════════════════════════════════════════════
#  GENERIC LINE-PLOT:  avg metric vs circuit size
# ═══════════════════════════════════════════════════════════════════════════════

def _avg_vs_size(
    df:        pd.DataFrame,
    out_dir:   pathlib.Path,
    y_col:     str,
    y_label:   str,
    # title:     str,
    filename:  str,
    methods:   list[str],
) -> None:
    """
    For each (num_qubits, method), plot the mean of y_col across all
    algorithms and QPU counts.  No original-baseline reference line.
    """
    if y_col not in df.columns:
        print(f"  [SKIP] column '{y_col}' not in dataframe — skipping {filename}")
        return

    grp = (
        df[df["method"].isin(methods)]
        .groupby(["num_qubits", "method"])[y_col]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for m in methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        ax.plot(
            sub["num_qubits"], sub[y_col],
            color=col, marker=marker, linewidth=2, markersize=6, label=lbl,
        )
        if not sub.empty:
            ax.annotate(lbl,
                        xy=(sub["num_qubits"].iloc[-1], sub[y_col].iloc[-1]),
                        xytext=(5, 0), textcoords="offset points",
                        color=col, fontsize=FONT_TICK - 6, va="center", fontweight="bold")

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel=y_label,
        # title=title,
    )
    ax.legend(handles=_method_legend(methods), fontsize=FONT_TICK, frameon=False, loc="upper left")
    _save(fig, filename, out_dir)


def _avg_vs_size_with_nonopt(
    df:         pd.DataFrame,
    out_dir:    pathlib.Path,
    y_col:      str,
    y_label:    str,
    # title:      str,
    filename:   str,
    methods:    list[str],
) -> None:
    """
    Like _avg_vs_size but includes the Non-optimised method as a per-partition
    baseline reference (dashed line).  This replaces the old full-circuit
    ``original_2q_gate_count`` reference which was on a different scale and
    inflated the apparent difference.

    ``nonopt`` data is always plotted as a dashed line regardless of whether
    it also appears in ``methods``, so the baseline is always visible even in
    the local+global-only variants.
    """
    if y_col not in df.columns:
        print(f"  [SKIP] column '{y_col}' not in dataframe — skipping {filename}")
        return

    all_methods = list(dict.fromkeys(methods + ["nonopt"]))   # preserve order, deduplicate
    grp = (
        df[df["method"].isin(all_methods)]
        .groupby(["num_qubits", "method"])[y_col]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Plot non-baseline methods first
    for m in methods:
        if m == "nonopt":
            continue
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        ax.plot(sub["num_qubits"], sub[y_col],
                color=col, marker=marker, linewidth=2, markersize=6, label=lbl)
        if not sub.empty:
            ax.annotate(lbl,
                        xy=(sub["num_qubits"].iloc[-1], sub[y_col].iloc[-1]),
                        xytext=(5, 0), textcoords="offset points",
                        color=col, fontsize=FONT_TICK - 6, va="center", fontweight="bold")

    # Always plot nonopt as dashed baseline
    nonopt_col, nonopt_marker, nonopt_lbl = METHOD_STYLE["nonopt"]
    sub_no = grp[grp["method"] == "nonopt"].sort_values("num_qubits")
    if not sub_no.empty:
        ax.plot(sub_no["num_qubits"], sub_no[y_col],
                color=nonopt_col, marker=nonopt_marker, linestyle="--",
                linewidth=1.8, markersize=5,
                label=f"{nonopt_lbl} (baseline)")
        ax.annotate(nonopt_lbl,
                    xy=(sub_no["num_qubits"].iloc[-1], sub_no[y_col].iloc[-1]),
                    xytext=(5, 0), textcoords="offset points",
                    color=nonopt_col, fontsize=FONT_TICK - 6, va="center", fontweight="bold")

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel=y_label,
        # title=title,
    )

    handles = _method_legend([m for m in methods if m != "nonopt"])
    handles.append(
        Line2D([0], [0], color=nonopt_col, linestyle="--", linewidth=1.8,
               marker=nonopt_marker, markersize=5, label=f"{nonopt_lbl} (baseline)")
    )
    ax.legend(handles=handles, fontsize=FONT_TICK, frameon=False, loc="upper left")
    _save(fig, filename, out_dir)



# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1 —  2Q gates   (no original reference)
# ═══════════════════════════════════════════════════════════════════════════════

def fig1(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    base = dict(
        df=df, out_dir=out_dir,
        y_col="avg_2q_gates_per_partition",
        y_label=" 2Q gates ",
        # title=" 2Q Gates per Partition vs Circuit Size\n"
        #       "(averaged across all QPU counts & algorithms)",
    )
    _avg_vs_size(**base, methods=["local", "global"],
                 filename="fig1_avg_2q.svg")
    _avg_vs_size(**base, methods=["local", "global", "hybrid"],
                 filename="fig1_avg_2q_hybrid.svg")
    _avg_vs_size(**base, methods=["local", "global", "hybrid", "nonopt"],
                 filename="fig1_avg_2q_all.svg")


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1b —  1Q gates 
# ═══════════════════════════════════════════════════════════════════════════════

def fig1b(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    base = dict(
        df=df, out_dir=out_dir,
        y_col="avg_1q_gates_per_partition",
        y_label=" 1Q gates ",
        # title=" 1Q Gates per Partition vs Circuit Size\n"
        #       "(averaged across all QPU counts & algorithms)",
    )
    _avg_vs_size(**base, methods=["local", "global"],
                 filename="fig1b_avg_1q.svg")
    _avg_vs_size(**base, methods=["local", "global", "hybrid"],
                 filename="fig1b_avg_1q_hybrid.svg")
    _avg_vs_size(**base, methods=["local", "global", "hybrid", "nonopt"],
                 filename="fig1b_avg_1q_all.svg")


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1 (with original) —  2Q gates  + original total reference
# ═══════════════════════════════════════════════════════════════════════════════

def fig1_with_orig(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    Local + Global per-partition avg with Non-optimised as the per-partition
    baseline (dashed line).  Replaces the old full-circuit original_2q_gate_count
    reference which was on a different scale and overstated the apparent gap.
    """
    _avg_vs_size_with_nonopt(
        df=df, out_dir=out_dir,
        y_col="avg_2q_gates_per_partition",
        y_label=" 2Q gates ",
        # title=" 2Q Gates per Partition vs Circuit Size — with Baseline\n"
        #       "(dashed = Non-optimised partition-only; averaged across all QPU counts & algorithms)",
        filename="fig1_avg_2q_with_orig.svg",
        methods=["local", "global"],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1b (with original) —  1Q gates  + original total reference
# ═══════════════════════════════════════════════════════════════════════════════

def fig1b_with_orig(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    Local + Global 1Q gates per-partition with Non-optimised baseline (dashed).
    """
    _avg_vs_size_with_nonopt(
        df=df, out_dir=out_dir,
        y_col="avg_1q_gates_per_partition",
        y_label=" 1Q gates ",
        # title=" 1Q Gates per Partition vs Circuit Size — with Baseline\n"
        #       "(dashed = Non-optimised partition-only; averaged across all QPU counts & algorithms)",
        filename="fig1b_avg_1q_with_orig.svg",
        methods=["local", "global"],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1c —  Circuit depth 
# ═══════════════════════════════════════════════════════════════════════════════

def fig1c(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    base = dict(
        df=df, out_dir=out_dir,
        y_col="avg_depth_per_partition",
        y_label=" Circuit depth ",
        # title=" Circuit Depth per Partition vs Circuit Size\n"
        #       "(averaged across all QPU counts & algorithms)",
    )
    _avg_vs_size(**base, methods=["local", "global"],
                 filename="fig1c_avg_depth.svg")
    _avg_vs_size(**base, methods=["local", "global", "hybrid"],
                 filename="fig1c_avg_depth_hybrid.svg")
    _avg_vs_size(**base, methods=["local", "global", "hybrid", "nonopt"],
                 filename="fig1c_avg_depth_all.svg")
    # Depth baseline variant (nonopt as reference)
    _avg_vs_size_with_nonopt(
        df=df, out_dir=out_dir,
        y_col="avg_depth_per_partition",
        y_label=" Circuit depth ",
        # title=" Circuit Depth per Partition vs Circuit Size — with Baseline\n"
        #       "(dashed = Non-optimised partition-only; averaged across all QPU counts & algorithms)",
        filename="fig1c_avg_depth_with_orig.svg",
        methods=["local", "global"],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 2 — Communication cost vs circuit size
# ═══════════════════════════════════════════════════════════════════════════════

def _comm_cost_plot(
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
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        ax.plot(sub["num_qubits"], sub["telegate_cost"],
                color=col, marker=marker, linewidth=2, markersize=6, label=lbl)
        if not sub.empty:
            ax.annotate(lbl,
                        xy=(sub["num_qubits"].iloc[-1], sub["telegate_cost"].iloc[-1]),
                        xytext=(5, 0), textcoords="offset points",
                        color=col, fontsize=FONT_TICK - 6, va="center", fontweight="bold")

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel=" Com. cost",
        # title="Communication Cost vs Circuit Size\n"
        #       "(averaged across all QPU counts & algorithms)",
    )
    ax.legend(handles=_method_legend(methods), fontsize=FONT_TICK, frameon=False, loc="upper left")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    _save(fig, filename, out_dir)


def fig2(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    _comm_cost_plot(df, out_dir, ["local", "global"],                     "fig2_comm_cost.svg")
    _comm_cost_plot(df, out_dir, ["local", "global", "hybrid"],           "fig2_comm_cost_hybrid.svg")
    _comm_cost_plot(df, out_dir, ["local", "global", "hybrid", "nonopt"], "fig2_comm_cost_all.svg")


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 3 — 2Q gate reduction vs Com. cost (scatter)
# ═══════════════════════════════════════════════════════════════════════════════

def _gate_reduction_scatter(
    df:       pd.DataFrame,
    out_dir:  pathlib.Path,
    methods:  list[str],
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = df[df["method"] == m]
        ax.scatter(sub["telegate_cost"], sub["gate_reduction"],
                   color=col, marker=marker, alpha=0.50, s=28,
                   label=lbl, zorder=3, edgecolors="none")

    lim_max = max(df["telegate_cost"].max(), df["gate_reduction"].max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], color="grey", linestyle=":",
            linewidth=1.2, label="Reduction = cost (ref.)", zorder=2)

    _style_ax(ax,
        xlabel="Communication cost (telegates)",
        ylabel="2Q gate reduction\n(original total − distributed total)",
        # title="2Q Gate Reduction vs Communication Cost\n"
        #       "(one point per circuit × QPU-count × method)",
    )
    ax.set_xlim(left=-0.5)
    ax.legend(handles=_method_legend(methods) + [
        Line2D([0], [0], color="grey", linestyle=":", lw=1.2, label="Reduction = cost (ref.)")
    ], fontsize=FONT_TICK, frameon=False)
    _save(fig, filename, out_dir)


def fig3(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    _gate_reduction_scatter(df, out_dir, ["local", "global"],
                            "fig3_gate_reduction_vs_comm.svg")
    _gate_reduction_scatter(df, out_dir, ["local", "global", "hybrid"],
                            "fig3_gate_reduction_vs_comm_hybrid.svg")
    _gate_reduction_scatter(df, out_dir, ["local", "global", "hybrid", "nonopt"],
                            "fig3_gate_reduction_vs_comm_all.svg")


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1d —  3Q gates 
# ═══════════════════════════════════════════════════════════════════════════════

def fig1d(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    Average 3-qubit gates  vs circuit size.
    Only meaningful when the dataset contains circuits with 3Q gates;
    silently skipped if the column is absent or all-zero.
    """
    col = "avg_3q_gates_per_partition"
    if col not in df.columns or df[col].sum() == 0:
        print(f"  [SKIP] no 3Q gate data — skipping fig1d")
        return

    base = dict(
        df=df, out_dir=out_dir,
        y_col=col,
        y_label=" 3Q gates ",
        # title=" 3Q Gates per Partition vs Circuit Size",
    )
    all_methods = [m for m in ["local", "global", "hybrid", "nonopt"]
                   if m in df["method"].unique()]
    _avg_vs_size(**base, methods=["local", "global"],
                 filename="fig1d_avg_3q.svg")
    _avg_vs_size(**base, methods=all_methods,
                 filename="fig1d_avg_3q_all.svg")


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 2b — Cross-partition 3Q gate cost vs circuit size
# ═══════════════════════════════════════════════════════════════════════════════

def fig2b(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    Mean cross-partition 3Q gate count vs circuit size, per method.
    Shows how many 3-qubit gates require inter-QPU communication.
    Silently skipped if the column is absent or all-zero.
    """
    col = "cross_partition_3q_gates"
    if col not in df.columns or df[col].sum() == 0:
        print(f"  [SKIP] no cross-partition 3Q gate data — skipping fig2b")
        return

    all_methods = [m for m in ["local", "global", "hybrid", "nonopt"]
                   if m in df["method"].unique()]

    grp = (
        df[df["method"].isin(all_methods)]
        .groupby(["num_qubits", "method"])[col]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in all_methods:
        c, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        ax.plot(sub["num_qubits"], sub[col],
                color=c, marker=marker, linewidth=2, markersize=6, label=lbl)

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel=" cross-partition 3Q gates",
        # title="Cross-Partition 3Q Gate Cost vs Circuit Size",
    )
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(handles=_method_legend(all_methods), fontsize=FONT_TICK, frameon=False, loc="upper left")
    _save(fig, "fig2b_cross_3q.svg", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  DRIVER % FIGURES — partial-R² contribution of each predictor group
# ═══════════════════════════════════════════════════════════════════════════════

# Predictor groups and how to encode them
# ----------------------------------------------------------------------------
# We fit a full OLS model then, for each group g, refit without g.
# contribution(g) = R²_full − R²_without_g
# All contributions are normalised so they sum to 100 % of the total
# explained variance (R²_full).
# ----------------------------------------------------------------------------

PREDICTOR_GROUPS: list[tuple[str, list[str], str]] = [
    # (group label,  columns,                   encoding)
    ("Circuit size",           ["num_qubits"],               "numeric"),
    ("Original 2Q gate count", ["original_2q_gate_count"],   "numeric"),
    ("Original 3Q gate count", ["original_3q_gate_count"],   "numeric"),
    ("Num QPUs",               ["num_qpus_tested"],           "numeric"),
    ("Method",                 ["method"],                    "onehot"),
    ("Algorithm",              ["alg_short"],                 "onehot"),
]


def _onehot(series: pd.Series) -> np.ndarray:
    """Pure-numpy one-hot encoding (drop-first to avoid multicollinearity)."""
    cats = sorted(series.unique())
    cols = []
    for cat in cats[1:]:          # drop first category
        cols.append((series == cat).astype(float).values)
    return np.column_stack(cols) if cols else np.zeros((len(series), 0))


def _r2_full_and_drops(
    df:     pd.DataFrame,
    target: str,
    groups: list[tuple[str, list[str], str]],
) -> tuple[float, dict[str, float]]:
    """
    Compute R²_full and the drop in R² when each predictor group is removed.
    Uses pure numpy OLS — no scikit-learn required.

    Returns
    -------
    r2_full : float
    drops   : dict  group_label → R²_full − R²_without_group
    """
    all_cols = [c for _, cols, _ in groups for c in cols]
    sub = df[[target] + all_cols].dropna()
    if len(sub) < 20:
        return 0.0, {lbl: 0.0 for lbl, _, _ in groups}

    y = sub[target].values

    def _build_X(exclude_label: str | None = None) -> np.ndarray:
        parts = []
        for lbl, cols, enc in groups:
            if lbl == exclude_label:
                continue
            if enc == "numeric":
                parts.append(sub[cols].values.astype(float))
            else:
                parts.append(_onehot(sub[cols[0]]))
        if not parts:
            return np.zeros((len(sub), 0))
        return np.hstack([p for p in parts if p.shape[1] > 0])

    def _r2(X: np.ndarray) -> float:
        if X.shape[1] == 0:
            return 0.0
        Xb = np.column_stack([np.ones(len(X)), X])
        coef, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)
        y_hat  = Xb @ coef
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    r2_full = _r2(_build_X())
    drops   = {lbl: max(0.0, r2_full - _r2(_build_X(lbl))) for lbl, _, _ in groups}
    return r2_full, drops


def _driver_pct_figure(
    df:       pd.DataFrame,
    out_dir:  pathlib.Path,
    target:   str,
    # title:    str,
    filename: str,
) -> None:
    """
    Horizontal stacked-bar chart.

    One bar per method.  Each bar is divided into segments whose width
    represents the % of explained variance attributable to each predictor
    group.  A small "unexplained" segment (grey) fills the gap to 100 %.

    This directly answers "how much does each factor drive this outcome?"
    """
    methods_present = [m for m in ["local", "global", "hybrid", "nonopt"]
                       if m in df["method"].unique()]
    group_labels = [lbl for lbl, _, _ in PREDICTOR_GROUPS]

    # ── Compute partial-R² contributions per method ──────────────────────────
    rows: list[dict] = []
    for m in methods_present:
        sub = df[df["method"] == m]
        r2_full, drops = _r2_full_and_drops(sub, target, PREDICTOR_GROUPS)

        total_drops = sum(drops.values()) or 1e-9
        # Normalise to % of R²_full; the rest is attributed to "Unexplained"
        pcts = {lbl: 100 * v / total_drops * r2_full for lbl, v in drops.items()}
        unexplained = max(0.0, 100 * (1 - r2_full))

        row = {"method": m, "r2_full": r2_full, "unexplained": unexplained}
        row.update(pcts)
        rows.append(row)

    results = pd.DataFrame(rows).set_index("method")
    # Order methods consistently
    results = results.reindex([m for m in ["local", "global", "hybrid", "nonopt"]
                                if m in results.index])

    # ── Build stacked bars ────────────────────────────────────────────────────
    n_bars   = len(results)
    bar_h    = 0.55
    y_pos    = np.arange(n_bars)

    fig, ax = plt.subplots(figsize=(10, 2.2 + n_bars * 0.9))

    seg_colours = {lbl: DRIVER_COLOURS[i % len(DRIVER_COLOURS)]
                   for i, lbl in enumerate(group_labels)}

    lefts = np.zeros(n_bars)
    for lbl in group_labels:
        vals = results[lbl].values if lbl in results.columns else np.zeros(n_bars)
        bars = ax.barh(y_pos, vals, left=lefts, height=bar_h,
                       color=seg_colours[lbl], label=lbl, zorder=3)
        # Annotate each segment if wide enough
        for bar, v, l in zip(bars, vals, lefts):
            if v >= 4:
                ax.text(l + v / 2, bar.get_y() + bar.get_height() / 2,
                        f"{v:.1f}%", ha="center", va="center",
                        fontsize=FONT_TICK - 1, color="white", fontweight="bold",
                        zorder=5)
        lefts += vals

    # Unexplained segment
    unexp = results["unexplained"].values
    bars  = ax.barh(y_pos, unexp, left=lefts, height=bar_h,
                    color="#cccccc", label="Unexplained (1−R²)", zorder=3,
                    hatch="//", edgecolor="#aaaaaa", linewidth=0.5)
    for bar, v, l in zip(bars, unexp, lefts):
        if v >= 4:
            ax.text(l + v / 2, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}%", ha="center", va="center",
                    fontsize=FONT_TICK - 1, color="#555555", fontweight="bold",
                    zorder=5)

    # ── Axes cosmetics ────────────────────────────────────────────────────────
    method_labels = []
    for m in results.index:
        r2 = results.loc[m, "r2_full"]
        col, _, disp = METHOD_STYLE[m]
        method_labels.append(f"{disp}\n(R²={r2:.2f})")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(method_labels, fontsize=FONT_LABEL)
    for tick, m in zip(ax.get_yticklabels(), results.index):
        tick.set_color(METHOD_STYLE[m][0])
        tick.set_fontweight("bold")

    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("% of explained variance", fontsize=FONT_LABEL)
    # ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold", pad=10)
    ax.tick_params(labelsize=FONT_TICK)
    # ax.grid(True, axis="x", alpha=GRID_ALPHA, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    # ── Legend ────────────────────────────────────────────────────────────────
    handles, labels = ax.get_legend_handles_labels()
    # ax.legend(handles, labels,
            #   loc="lower center", bbox_to_anchor=(0.5, -0.28),
            #   ncol=min(4, len(handles)),
            #   fontsize=FONT_TICK, frameon=False)

    # fig.tight_layout()
    _save(fig, filename, out_dir)


def fig_drivers(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    Two driver % figures:
      1. What drives Com. cost (telegate_cost)?
      2. What drives computation benefit (2Q gate reduction)?

    Each figure shows one horizontal stacked bar per method, where each
    segment's width = % of explained variance attributable to that predictor.
    """
    _driver_pct_figure(
        df, out_dir,
        target   = "telegate_cost",
        # title    = "Drivers of Communication Cost\n"
        #            "(% of explained variance per predictor — partial R²)",
        filename = "fig_drivers_comm_cost_pct.svg",
    )
    _driver_pct_figure(
        df, out_dir,
        target   = "gate_reduction",
        # title    = "Drivers of Computation Benefit (2Q Gate Reduction)\n"
        #            "(% of explained variance per predictor — partial R²)",
        filename = "fig_drivers_computation_pct.svg",
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 4 — Execution time vs circuit size
# ═══════════════════════════════════════════════════════════════════════════════

def _time_vs_size_plot(
    df:       pd.DataFrame,
    out_dir:  pathlib.Path,
    methods:  list[str],
    filename: str,
    log_y:    bool = False,
) -> None:
    """
    Median execution time (seconds) per method as a function of circuit size
    (num_qubits), averaged across all algorithms and QPU counts.

    Parameters
    ----------
    log_y : if True, use a log-scale Y axis to expose order-of-magnitude gaps
            between cheap strategies (nonopt) and expensive ones (hybrid).
    """
    if "time_sec" not in df.columns:
        print(f"  [SKIP] column 'time_sec' not in dataframe — skipping {filename}")
        return

    grp = (
        df[df["method"].isin(methods)]
        .groupby(["num_qubits", "method"])["time_sec"]
        .agg(median="median", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for m in methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp[grp["method"] == m].sort_values("num_qubits")
        if sub.empty:
            continue
        xs = sub["num_qubits"].values
        med = sub["median"].values
        p25 = sub["p25"].values
        p75 = sub["p75"].values

        ax.plot(xs, med, color=col, marker=marker, linewidth=2, markersize=6, label=lbl, zorder=3)
        ax.fill_between(xs, p25, p75, color=col, alpha=0.12, linewidth=0, zorder=2)

    scale_note = " (log scale)" if log_y else ""
    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel=f"Execution time (s){scale_note}",
        # title=f"Execution Time vs Circuit Size{scale_note}\n"
        #       "(median ± IQR, averaged across all QPU counts & algorithms)",
    )
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{v:.3g}s"
        ))
    else:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.2g}s"))

    ax.legend(handles=_method_legend(methods), fontsize=FONT_TICK, frameon=False, loc="upper left")
    _save(fig, filename, out_dir)


def _time_overhead_plot(
    df:      pd.DataFrame,
    out_dir: pathlib.Path,
) -> None:
    """
    Time overhead relative to the non-optimised baseline.

    For each (num_qubits, k) combination, divide each method's time_sec by the
    nonopt time for the same (algorithm, num_qubits, k) row.  Plot the median
    ratio per circuit size.

    A ratio of 1.0 means the method takes the same time as a plain partition.
    Hybrid is expected to be ~2× global (two optimise passes).
    """
    if "time_sec" not in df.columns or "nonopt" not in df["method"].unique():
        print("  [SKIP] time_sec or nonopt rows missing — skipping fig4_time_overhead.svg")
        return

    # Pivot so each (alg, n_qubits, num_qpus_tested) has one column per method
    pivot = df.pivot_table(
        index=["algorithm_name", "num_qubits", "num_qpus_tested"],
        columns="method",
        values="time_sec",
    ).reset_index()

    optimised_methods = [m for m in ["local", "global", "hybrid"] if m in pivot.columns]
    if "nonopt" not in pivot.columns or not optimised_methods:
        print("  [SKIP] nonopt column missing after pivot — skipping fig4_time_overhead.svg")
        return

    # Compute ratios, drop rows where nonopt is zero/NaN
    pivot = pivot[pivot["nonopt"] > 0].copy()
    for m in optimised_methods:
        if m in pivot.columns:
            pivot[f"{m}_ratio"] = pivot[m] / pivot["nonopt"]

    # Median ratio per circuit size
    ratio_cols = [f"{m}_ratio" for m in optimised_methods]
    grp = (
        pivot.groupby("num_qubits")[ratio_cols]
        .median()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for m in optimised_methods:
        col, marker, lbl = METHOD_STYLE[m]
        sub = grp.sort_values("num_qubits")
        if f"{m}_ratio" not in sub.columns:
            continue
        ax.plot(sub["num_qubits"], sub[f"{m}_ratio"],
                color=col, marker=marker, linewidth=2, markersize=6, label=lbl, zorder=3)

    # Reference line at 1× (= nonopt speed)
    ax.axhline(1.0, color=NONOPT_COL, linestyle="--", linewidth=1.6,
               label="Non-optimised (1×)", zorder=2)

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel="Time overhead\n(× non-optimised baseline)",
        # title="Execution Time Overhead vs Circuit Size\n"
        #       "(median ratio relative to non-optimised partition)",
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}×"))

    legend_handles = _method_legend(optimised_methods) + [
        Line2D([0], [0], color=NONOPT_COL, linestyle="--", linewidth=1.6,
               label="Non-optimised (1×)")
    ]
    ax.legend(handles=legend_handles, fontsize=FONT_TICK, frameon=False, loc="upper left")
    _save(fig, "fig4_time_overhead.svg", out_dir)


def export_time_csv(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    Write timing_summary.csv to out_dir.

    One row per method, averaged across all circuit sizes, algorithms, and QPU counts.
    Columns: method, mean_time_sec, median_time_sec, std_time_sec,
             min_time_sec, max_time_sec, n_observations.
    """
    if "time_sec" not in df.columns:
        print("  [SKIP] column 'time_sec' not in dataframe — skipping timing_summary.csv")
        return

    summary = (
        df.groupby("method")["time_sec"]
        .agg(
            mean_time_sec   ="mean",
            median_time_sec ="median",
            std_time_sec    ="std",
            min_time_sec    ="min",
            max_time_sec    ="max",
            n_observations  ="count",
        )
        .reset_index()
    )

    float_cols = [c for c in summary.columns if c.endswith("_sec")]
    summary[float_cols] = summary[float_cols].round(6)

    path = out_dir / "timing_summary.csv"
    summary.sort_values("mean_time_sec").to_csv(path, index=False)
    print(f"  saved {path}  ({len(summary)} rows)")


def fig4(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    """
    FIG 4 — Execution time vs circuit size.

    Three SVGs + one CSV:
      fig4_time_vs_size.svg        — absolute time, linear Y
      fig4_time_vs_size_log.svg    — absolute time, log Y (reveals nonopt vs optimised gap)
      fig4_time_overhead.svg       — time relative to non-optimised baseline (×)
      timing_summary.csv           — mean/median/std/min/max per method (one row per method)
    """
    all_methods = [m for m in ["local", "global", "hybrid", "nonopt"]
                   if m in df["method"].unique()]

    _time_vs_size_plot(df, out_dir, all_methods,
                       "fig4_time_vs_size.svg", log_y=False)
    _time_vs_size_plot(df, out_dir, all_methods,
                       "fig4_time_vs_size_log.svg", log_y=True)
    _time_overhead_plot(df, out_dir)
    export_time_csv(df, out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results_telegate.csv"
    out_dir  = pathlib.Path("figures")
    out_dir.mkdir(exist_ok=True)

    print(f"Loading {csv_path} …")
    df = load(csv_path)
    print(
        f"  {len(df)} rows | "
        f"{df['algorithm_name'].nunique()} algorithms | "
        f"{df['num_qubits'].nunique()} circuit sizes | "
        f"methods: {sorted(df['method'].unique())}"
    )

    print("\nGenerating figures …")
    fig1(df, out_dir)             # 3 files: fig1_avg_2q.svg + _hybrid + _all
    fig1_with_orig(df, out_dir)   # 1 file:  fig1_avg_2q_with_orig.svg  (nonopt baseline)
    fig1b(df, out_dir)            # 3 files: fig1b_avg_1q.svg + _hybrid + _all
    fig1b_with_orig(df, out_dir)  # 1 file:  fig1b_avg_1q_with_orig.svg (nonopt baseline)
    fig1c(df, out_dir)            # 4 files: fig1c_avg_depth.svg + _hybrid + _all + _with_orig
    fig1d(df, out_dir)            # 2 files: fig1d_avg_3q.svg + _all  (skipped if no 3Q gates)
    fig2(df, out_dir)             # 3 files: fig2_comm_cost.svg + _hybrid + _all
    fig2b(df, out_dir)            # 1 file:  fig2b_cross_3q.svg       (skipped if no 3Q gates)
    fig3(df, out_dir)             # 3 files: fig3_gate_reduction_vs_comm.svg + _hybrid + _all
    fig_drivers(df, out_dir)      # 2 files: drivers_comm_cost_pct + drivers_computation_pct
    fig4(df, out_dir)             # 3 SVGs + 1 CSV: time figures + timing_summary.csv

    print("\nAll done — up to 25 SVGs + 1 CSV written to ./figures/  (3Q figures skipped if no 3Q gates in dataset)")


if __name__ == "__main__":
    main()