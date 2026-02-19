"""
analyse_results.py
==================
Reads results.csv produced by analyse_distribution.py and writes 5 SVG figures:

  fig1_avg_2q_vs_circuit_size.svg   — avg 2Q gates/partition vs circuit size
  fig1b_local_minus_global_2q.svg   — local minus global 2Q difference vs circuit size
  fig2_comm_cost_vs_circuit_size.svg — comm cost vs circuit size
  fig3_gate_reduction_vs_comm_cost.svg — 2Q gate reduction vs comm cost (scatter)
  fig4_drivers_gate_reduction.svg  — what drives 2Q gate reduction (4-panel)
  fig5_drivers_comm_cost.svg       — what drives comm cost (4-panel)
  fig6_local_vs_global_distributions.svg — violin plots of local-global differences
  fig7_difference_heatmaps.svg     — heatmap of differences by algorithm × QPU count

Usage:
  python analyse_results.py [results.csv]   # defaults to results.csv
"""

import sys
import pathlib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from scipy import stats

matplotlib.use("Agg")   # headless / SVG-safe backend

# ── Palette ──────────────────────────────────────────────────────────────────
LOCAL_COL   = "#2166ac"   # blue
GLOBAL_COL  = "#d6604d"   # red-orange
ORIG_COL    = "#4dac26"   # green (dotted reference)
GRID_ALPHA  = 0.25
FONT_TITLE  = 13
FONT_LABEL  = 11
FONT_TICK   = 9
FIG_DPI     = 150

ALG_PALETTE = [
    "#e41a1c","#377eb8","#4daf4a","#984ea3",
    "#ff7f00","#a65628","#f781bf","#999999",
    "#8dd3c7","#ffffb3","#bebada","#fb8072",
]

# ── Load & enrich ─────────────────────────────────────────────────────────────

def load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # derived columns
    df["total_2q_after"]  = df["avg_2q_gates_per_partition"] * df["num_partitions"]
    df["gate_reduction"]  = df["original_2q_gate_count"] - df["total_2q_after"]
    # gate_reduction as a fraction of original (NaN-safe)
    df["gate_reduction_frac"] = np.where(
        df["original_2q_gate_count"] > 0,
        df["gate_reduction"] / df["original_2q_gate_count"],
        np.nan,
    )

    # short algorithm label (strip trailing _indep_qiskit etc.)
    df["alg_short"] = (
        df["algorithm_name"]
        .str.replace(r"_indep_qiskit$", "", regex=True)
        .str.replace(r"_indep$", "", regex=True)
        .str.replace("_", "-")
    )

    # 1Q gate reduction (requires new columns from updated main.py)
    if "avg_1q_gates_per_partition" in df.columns:
        df["total_1q_after"] = df["avg_1q_gates_per_partition"] * df["num_partitions"]
    if "avg_total_gates_per_partition" in df.columns:
        df["total_gates_after"] = df["avg_total_gates_per_partition"] * df["num_partitions"]

    return df


def _save(fig, name: str, out_dir: pathlib.Path):
    path = out_dir / name
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def _style_ax(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, fontsize=FONT_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONT_LABEL)
    ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold")
    ax.tick_params(labelsize=FONT_TICK)
    ax.grid(True, alpha=GRID_ALPHA, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — Avg 2Q gates per partition  vs  circuit size
# ─────────────────────────────────────────────────────────────────────────────

def fig1(df: pd.DataFrame, out_dir: pathlib.Path):
    """
    For each (num_qubits, method), average avg_2q_gates_per_partition across
    all algorithms and all QPU counts.
    The dotted line shows the original_2q_gate_count (total, not per-partition)
    averaged per circuit size — same value for both methods so shown once.
    """
    grp = (
        df.groupby(["num_qubits", "method"])["avg_2q_gates_per_partition"]
        .mean()
        .reset_index()
    )
    orig = (
        df.drop_duplicates(["algorithm_name", "num_qubits"])
        .groupby("num_qubits")["original_2q_gate_count"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for method, col, marker in [("local", LOCAL_COL, "o"), ("global", GLOBAL_COL, "s")]:
        sub = grp[grp["method"] == method].sort_values("num_qubits")
        ax.plot(
            sub["num_qubits"], sub["avg_2q_gates_per_partition"],
            color=col, marker=marker, linewidth=2, markersize=6,
            label=f"{method.capitalize()} (partition avg)",
        )

    ax.plot(
        orig["num_qubits"], orig["original_2q_gate_count"],
        color=ORIG_COL, linestyle="--", linewidth=1.8, marker="^", markersize=5,
        label="Original total 2Q gates (reference)",
    )

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel="Avg 2Q gates per partition",
        title="Avg 2Q Gates per Partition vs Circuit Size\n(averaged across all QPU counts & algorithms)",
    )
    ax.legend(fontsize=FONT_TICK, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig1_avg_2q_vs_circuit_size.svg", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1b — Local minus Global difference  vs  circuit size
# ─────────────────────────────────────────────────────────────────────────────

def fig1b(df: pd.DataFrame, out_dir: pathlib.Path):
    """
    For each num_qubits, compute:
        diff = avg_2q_per_partition(local) − avg_2q_per_partition(global)

    Positive → local leaves more gates per partition than global (global wins).
    Negative → global leaves more gates per partition than local (local wins).

    Individual per-(algorithm, QPU-count) differences are shown as a light
    scatter strip so the spread is visible alongside the mean trend.
    """
    local_df  = df[df["method"] == "local" ][["algorithm_name", "num_qubits",
                                               "num_qpus_tested",
                                               "avg_2q_gates_per_partition"]]
    global_df = df[df["method"] == "global"][["algorithm_name", "num_qubits",
                                               "num_qpus_tested",
                                               "avg_2q_gates_per_partition"]]
    merged = local_df.merge(
        global_df,
        on=["algorithm_name", "num_qubits", "num_qpus_tested"],
        suffixes=("_local", "_global"),
    )
    merged["diff"] = (merged["avg_2q_gates_per_partition_local"]
                    - merged["avg_2q_gates_per_partition_global"])

    mean_diff   = merged.groupby("num_qubits")["diff"].mean().reset_index()
    mean_sorted = mean_diff.sort_values("num_qubits")

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # ── Background scatter: every individual (circuit × QPU-count) diff ──
    rng    = np.random.default_rng(42)
    jitter = rng.uniform(-0.18, 0.18, len(merged))
    ax.scatter(
        merged["num_qubits"] + jitter, merged["diff"],
        color="#aaaaaa", alpha=0.30, s=14, zorder=2, edgecolors="none",
        label="Individual (circuit × QPU count)",
    )

    # ── Mean trend line ───────────────────────────────────────────────────
    ax.plot(
        mean_sorted["num_qubits"], mean_sorted["diff"],
        color="#333333", marker="D", linewidth=2.2, markersize=6,
        zorder=4, label="Mean difference",
    )

    # ── Zero reference ────────────────────────────────────────────────────
    ax.axhline(0, color="black", linewidth=1.0, linestyle="--",
               zorder=3, alpha=0.7)

    # ── Shaded bands so sign is instantly readable ────────────────────────
    xpad = 0.6
    ax.set_xlim(mean_sorted["num_qubits"].min() - xpad,
                mean_sorted["num_qubits"].max() + xpad)
    ylo, yhi = ax.get_ylim()
    if yhi > 0:
        ax.axhspan(0, yhi, color=LOCAL_COL,  alpha=0.07, zorder=1)
    if ylo < 0:
        ax.axhspan(ylo, 0, color=GLOBAL_COL, alpha=0.07, zorder=1)

    # Text labels for the shaded regions
    mid_x = mean_sorted["num_qubits"].median()
    if yhi > 0:
        ax.text(mid_x, yhi * 0.85, "Local leaves more gates\n(Global optimises better)",
                ha="center", va="top", fontsize=FONT_TICK - 1,
                color=LOCAL_COL, style="italic")
    if ylo < 0:
        ax.text(mid_x, ylo * 0.85, "Global leaves more gates\n(Local optimises better)",
                ha="center", va="bottom", fontsize=FONT_TICK - 1,
                color=GLOBAL_COL, style="italic")

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel="Avg 2Q gates per partition  (local − global)",
        title="Local vs Global: 2Q Gate Difference per Partition\n"
              "(averaged across all QPU counts & algorithms)",
    )
    ax.legend(fontsize=FONT_TICK, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig1b_local_minus_global_2q.svg", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 — Communication cost  vs  circuit size
# ─────────────────────────────────────────────────────────────────────────────

def fig2(df: pd.DataFrame, out_dir: pathlib.Path):
    grp = (
        df.groupby(["num_qubits", "method"])["total_comm_cost"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for method, col, marker in [("local", LOCAL_COL, "o"), ("global", GLOBAL_COL, "s")]:
        sub = grp[grp["method"] == method].sort_values("num_qubits")
        ax.plot(
            sub["num_qubits"], sub["total_comm_cost"],
            color=col, marker=marker, linewidth=2, markersize=6,
            label=f"{method.capitalize()}",
        )

    _style_ax(ax,
        xlabel="Circuit size (num qubits)",
        ylabel="Avg communication cost\n(cross-partition 2Q gates)",
        title="Communication Cost vs Circuit Size\n(averaged across all QPU counts & algorithms)",
    )
    ax.legend(fontsize=FONT_TICK, framealpha=0.9)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    _save(fig, "fig2_comm_cost_vs_circuit_size.svg", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 — 2Q gate reduction  vs  comm cost  (scatter)
# ─────────────────────────────────────────────────────────────────────────────

def fig3(df: pd.DataFrame, out_dir: pathlib.Path):
    fig, ax = plt.subplots(figsize=(7, 5))

    for method, col, marker, zorder in [
        ("local",  LOCAL_COL,  "o", 3),
        ("global", GLOBAL_COL, "s", 4),
    ]:
        sub = df[df["method"] == method]
        ax.scatter(
            sub["total_comm_cost"], sub["gate_reduction"],
            color=col, marker=marker, alpha=0.55, s=30,
            label=f"{method.capitalize()}", zorder=zorder,
            edgecolors="none",
        )

    # reference line: reduction == cost  (all removed gates become comm)
    lim_max = max(df["total_comm_cost"].max(), df["gate_reduction"].max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], color="grey", linestyle=":", linewidth=1.2,
            label="Reduction = cost (reference)", zorder=2)

    _style_ax(ax,
        xlabel="Communication cost (cross-partition 2Q gates)",
        ylabel="2Q gate reduction\n(original total − distributed total)",
        title="2Q Gate Reduction vs Communication Cost\n(one point per circuit × QPU-count × method)",
    )
    ax.set_xlim(left=-0.5)
    ax.legend(fontsize=FONT_TICK, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig3_gate_reduction_vs_comm_cost.svg", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers for the 4-panel driver plots
# ─────────────────────────────────────────────────────────────────────────────

def _scatter_with_fit(ax, x, y, col, alpha=0.45, s=20):
    """Scatter + OLS regression line + R² annotation."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    ax.scatter(x, y, color=col, alpha=alpha, s=s, edgecolors="none", zorder=3)
    if len(x) > 2:
        slope, intercept, r, p, _ = stats.linregress(x, y)
        xs = np.linspace(x.min(), x.max(), 200)
        ax.plot(xs, slope * xs + intercept, color=col, linewidth=1.8, zorder=4)
        ax.annotate(
            f"R²={r**2:.2f}",
            xy=(0.97, 0.07), xycoords="axes fraction",
            ha="right", va="bottom", fontsize=FONT_TICK,
            color=col, fontweight="bold",
        )


def _boxplot_cat(ax, df_sub, cat_col, y_col, palette, order=None, rot=30):
    """Box plot grouped by a categorical column."""
    cats = order or sorted(df_sub[cat_col].unique())
    data = [df_sub.loc[df_sub[cat_col] == c, y_col].dropna().values for c in cats]
    bp = ax.boxplot(
        data, patch_artist=True, notch=False,
        medianprops=dict(color="white", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker="o", markersize=3, alpha=0.4, linestyle="none"),
        widths=0.55,
    )
    for patch, col in zip(bp["boxes"], [palette[i % len(palette)] for i in range(len(cats))]):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats, rotation=rot, ha="right", fontsize=FONT_TICK - 1)


def _make_driver_fig(df: pd.DataFrame, y_col: str, y_label: str,
                     title_prefix: str, filename: str, out_dir: pathlib.Path):
    """
    4-panel figure examining what drives `y_col`:
      [a] scatter vs original 2Q gate count
      [b] box plot by algorithm
      [c] box plot local vs global
      [d] scatter vs number of QPUs (proxy for number of cuts)
    """
    alg_order  = sorted(df["alg_short"].unique())
    alg_colors = {a: ALG_PALETTE[i % len(ALG_PALETTE)] for i, a in enumerate(alg_order)}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"{title_prefix}: Drivers of {y_label}",
        fontsize=FONT_TITLE + 1, fontweight="bold", y=1.01,
    )

    # ── Panel a — original circuit size ──────────────────────────────────────
    ax = axes[0, 0]
    for method, col in [("local", LOCAL_COL), ("global", GLOBAL_COL)]:
        sub = df[df["method"] == method]
        _scatter_with_fit(ax, sub["original_2q_gate_count"], sub[y_col], col, s=18)
    _style_ax(ax,
        xlabel="Original 2Q gate count",
        ylabel=y_label,
        title="(a) Original circuit size",
    )
    ax.legend(
        handles=[Line2D([0],[0], color=LOCAL_COL, lw=2, label="Local"),
                 Line2D([0],[0], color=GLOBAL_COL, lw=2, label="Global")],
        fontsize=FONT_TICK, framealpha=0.9,
    )

    # ── Panel b — algorithm origin ────────────────────────────────────────────
    ax = axes[0, 1]
    _boxplot_cat(ax, df, "alg_short", y_col,
                 [alg_colors[a] for a in alg_order], order=alg_order)
    _style_ax(ax, xlabel="Algorithm", ylabel=y_label, title="(b) Algorithm origin")
    # add individual points overlaid
    for i, alg in enumerate(alg_order, start=1):
        sub = df.loc[df["alg_short"] == alg, y_col].dropna()
        ax.scatter(
            np.random.default_rng(42).uniform(i - 0.2, i + 0.2, len(sub)),
            sub, color=alg_colors[alg], alpha=0.35, s=12, zorder=5, edgecolors="none",
        )

    # ── Panel c — local vs global ─────────────────────────────────────────────
    ax = axes[1, 0]
    _boxplot_cat(ax, df, "method", y_col,
                 [LOCAL_COL, GLOBAL_COL], order=["local", "global"], rot=0)
    _style_ax(ax, xlabel="Method", ylabel=y_label, title="(c) Local vs Global")
    # overlay points, jittered
    for i, (method, col) in enumerate([("local", LOCAL_COL), ("global", GLOBAL_COL)], start=1):
        sub = df.loc[df["method"] == method, y_col].dropna()
        ax.scatter(
            np.random.default_rng(42).uniform(i - 0.25, i + 0.25, len(sub)),
            sub, color=col, alpha=0.3, s=14, zorder=5, edgecolors="none",
        )

    # ── Panel d — number of QPUs (cuts) ──────────────────────────────────────
    ax = axes[1, 1]
    # box per QPU count, coloured by position
    qpu_vals = sorted(df["num_qpus_tested"].unique())
    n_qpu    = len(qpu_vals)
    cmap     = matplotlib.colormaps.get_cmap("viridis").resampled(n_qpu)
    qpu_palette = [matplotlib.colors.to_hex(cmap(i)) for i in range(n_qpu)]

    _boxplot_cat(ax, df, "num_qpus_tested", y_col,
                 qpu_palette, order=qpu_vals, rot=0)
    _style_ax(ax, xlabel="Number of QPUs", ylabel=y_label,
              title="(d) Number of QPUs / cuts")
    # overlay scatter per method
    for method, col, m in [("local", LOCAL_COL, "o"), ("global", GLOBAL_COL, "s")]:
        sub = df[df["method"] == method]
        jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(sub))
        xpos   = sub["num_qpus_tested"].map(
            {v: i + 1 for i, v in enumerate(qpu_vals)}
        ) + jitter
        ax.scatter(xpos, sub[y_col], color=col, alpha=0.25, s=12,
                   marker=m, zorder=5, edgecolors="none")

    fig.tight_layout()
    _save(fig, filename, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 — Drivers of 2Q gate reduction
# ─────────────────────────────────────────────────────────────────────────────

def fig4(df: pd.DataFrame, out_dir: pathlib.Path):
    _make_driver_fig(
        df, y_col="gate_reduction",
        y_label="2Q gate reduction",
        title_prefix="Fig 4",
        filename="fig4_drivers_gate_reduction.svg",
        out_dir=out_dir,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 — Drivers of communication cost
# ─────────────────────────────────────────────────────────────────────────────

def fig5(df: pd.DataFrame, out_dir: pathlib.Path):
    _make_driver_fig(
        df, y_col="total_comm_cost",
        y_label="Communication cost",
        title_prefix="Fig 5",
        filename="fig5_drivers_comm_cost.svg",
        out_dir=out_dir,
    )



# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 — Distribution of local-vs-global differences (violin / box)
#          Shows spread, not just mean, across three metrics
# ─────────────────────────────────────────────────────────────────────────────

def fig6(df: pd.DataFrame, out_dir: pathlib.Path):
    """
    For each (algorithm, num_qubits, num_qpus_tested) pair, compute
    local − global for three metrics:
      • avg 2Q gates per partition
      • avg 1Q gates per partition  (if available)
      • avg depth per partition      (if available)

    Shows violin plots so the full distribution is visible — not just means.
    This directly addresses whether averaging hides the real signal.
    """
    metrics = [("avg_2q_gates_per_partition", "Avg 2Q gates / partition")]
    if "avg_1q_gates_per_partition" in df.columns:
        metrics.append(("avg_1q_gates_per_partition", "Avg 1Q gates / partition"))
    if "avg_depth_per_partition" in df.columns:
        metrics.append(("avg_depth_per_partition", "Avg depth / partition"))

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    local_df  = df[df["method"] == "local"]
    global_df = df[df["method"] == "global"]
    key_cols  = ["algorithm_name", "num_qubits", "num_qpus_tested"]

    for ax, (col, label) in zip(axes, metrics):
        merged = local_df[key_cols + [col]].merge(
            global_df[key_cols + [col]],
            on=key_cols, suffixes=("_local", "_global"),
        )
        merged["diff"] = merged[f"{col}_local"] - merged[f"{col}_global"]
        diffs = merged["diff"].dropna().values

        # Violin
        parts = ax.violinplot(diffs, positions=[0], showmedians=True,
                              showextrema=True, widths=0.7)
        for pc in parts["bodies"]:
            pc.set_facecolor("#cccccc"); pc.set_alpha(0.7)
        parts["cmedians"].set_color("#333333"); parts["cmedians"].set_linewidth(2)

        # Overlaid strip
        rng    = np.random.default_rng(42)
        jitter = rng.uniform(-0.15, 0.15, len(diffs))
        pos_mask = diffs > 0
        neg_mask = diffs < 0
        ax.scatter(jitter[pos_mask], diffs[pos_mask],
                   color=LOCAL_COL,  alpha=0.35, s=10, zorder=3, edgecolors="none")
        ax.scatter(jitter[neg_mask], diffs[neg_mask],
                   color=GLOBAL_COL, alpha=0.35, s=10, zorder=3, edgecolors="none")
        ax.scatter(jitter[~pos_mask & ~neg_mask], diffs[~pos_mask & ~neg_mask],
                   color="#888888", alpha=0.35, s=10, zorder=3, edgecolors="none")

        ax.axhline(0, color="black", linewidth=1.1, linestyle="--", alpha=0.7)

        pct_local_worse  = 100 * pos_mask.sum() / len(diffs) if len(diffs) else 0
        pct_global_worse = 100 * neg_mask.sum() / len(diffs) if len(diffs) else 0
        ax.set_title(
            f"{label}\n(local − global)\n"
            f"Local worse: {pct_local_worse:.0f}%  |  Global worse: {pct_global_worse:.0f}%",
            fontsize=FONT_TICK + 1, fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_ylabel("Difference (local − global)", fontsize=FONT_LABEL)
        ax.tick_params(labelsize=FONT_TICK)
        ax.grid(True, axis="y", alpha=GRID_ALPHA, linewidth=0.6)
        ax.spines[["top", "right", "bottom"]].set_visible(False)

        # Annotation: median
        med = np.median(diffs)
        ax.annotate(f"median={med:.2f}", xy=(0.5, 0.02), xycoords="axes fraction",
                    ha="center", fontsize=FONT_TICK, color="#333333")

    fig.suptitle(
        "Distribution of Local vs Global Differences\n"
        "(each point = one circuit × QPU-count pair)",
        fontsize=FONT_TITLE, fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, "fig6_local_vs_global_distributions.svg", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 — Difference broken down by QPU count and by algorithm
#          Reveals whether averaging across these hides the signal
# ─────────────────────────────────────────────────────────────────────────────

def fig7(df: pd.DataFrame, out_dir: pathlib.Path):
    """
    Heatmaps of mean(local − global) for:
      [left]  rows = algorithm, cols = num_qpus_tested
      [right] rows = num_qubits, cols = num_qpus_tested

    White = no difference. Blue = local worse. Red = global worse.
    Immediately shows whether the averaging in fig1 was hiding a pattern.
    """
    col_metric = "avg_2q_gates_per_partition"

    local_df  = df[df["method"] == "local"]
    global_df = df[df["method"] == "global"]
    key_cols  = ["algorithm_name", "alg_short", "num_qubits", "num_qpus_tested"]

    merged = local_df[key_cols + [col_metric]].merge(
        global_df[["algorithm_name", "num_qubits", "num_qpus_tested", col_metric]],
        on=["algorithm_name", "num_qubits", "num_qpus_tested"],
        suffixes=("_local", "_global"),
    )
    merged["diff"] = merged[f"{col_metric}_local"] - merged[f"{col_metric}_global"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, row_col, row_label in [
        (axes[0], "alg_short",    "Algorithm"),
        (axes[1], "num_qubits",   "Circuit size (qubits)"),
    ]:
        pivot = (
            merged.groupby([row_col, "num_qpus_tested"])["diff"]
            .mean()
            .unstack("num_qpus_tested")
        )
        # symmetric colormap centred on zero
        vmax = max(abs(pivot.values[np.isfinite(pivot.values)].max()),
                   abs(pivot.values[np.isfinite(pivot.values)].min()),
                   0.01)

        im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, origin="upper")
        plt.colorbar(im, ax=ax, label="Mean diff (local − global)", shrink=0.8)

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=FONT_TICK)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=FONT_TICK - 1)
        ax.set_xlabel("Num QPUs", fontsize=FONT_LABEL)
        ax.set_ylabel(row_label, fontsize=FONT_LABEL)
        ax.set_title(
            f"Mean 2Q diff (local−global)\nby {row_label} × QPU count",
            fontsize=FONT_TITLE, fontweight="bold",
        )

        # Annotate cells with the value
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=6, color="white" if abs(val) > vmax * 0.5 else "black")

    fig.tight_layout()
    _save(fig, "fig7_difference_heatmaps.svg", out_dir)

# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
    out_dir  = pathlib.Path("figures")
    out_dir.mkdir(exist_ok=True)

    print(f"Loading {csv_path} …")
    df = load(csv_path)
    print(f"  {len(df)} rows | "
          f"{df['algorithm_name'].nunique()} algorithms | "
          f"{df['num_qubits'].nunique()} circuit sizes | "
          f"methods: {sorted(df['method'].unique())}")

    print("\nGenerating figures …")
    fig1(df, out_dir)
    fig1b(df, out_dir)
    fig2(df, out_dir)
    fig3(df, out_dir)
    fig4(df, out_dir)
    fig5(df, out_dir)
    fig6(df, out_dir)
    fig7(df, out_dir)
    print("\nAll done — SVGs written to ./figures/")


if __name__ == "__main__":
    main()