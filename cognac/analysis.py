import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
    
# Set publication-quality style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
})

output_dir = Path("paper_figures")
output_dir.mkdir(exist_ok=True)

# Load data
df = pd.read_csv('cutting_results_all.csv')

# Clean technique names for better readability
technique_mapping = {
    '1_post_partitioning': 'Post-Partitioning',
    '2_pre_partitioning': 'Pre-Partitioning',
    '3_only_preopt': 'Pre-Opt Only',
    '4_only_distribution': 'Distribution Only'
}
df['technique_clean'] = df['technique'].map(technique_mapping)

# Algorithm name mapping
algo_mapping = {
    'dj': 'DJ',
    'qft': 'QFT',
    'portfoliovqe': 'Portfolio VQE',
    'qaoa': 'QAOA'
}
df['algorithm_clean'] = df['algorithm'].map(algo_mapping)

# Filter out rows with missing critical data
df_complete = df[df['time_sec'].notna() & df['error_rate'].notna()].copy()

# ============= STATISTICAL SUMMARY =============
print("="*80)
print("COMPREHENSIVE STATISTICAL ANALYSIS")
print("="*80)

# Overall comparison
print("\n1. OVERALL PRE vs POST PARTITIONING COMPARISON")
print("-"*80)
pre_post = df_complete[df_complete['technique_clean'].isin(['Pre-Partitioning', 'Post-Partitioning'])]
if len(pre_post) > 0:
    summary = pre_post.groupby('technique_clean').agg({
        'time_sec': ['mean', 'std', 'median', 'count'],
        'error_rate': ['mean', 'std', 'median']
    }).round(4)
    print(summary)
    
    # Calculate percentage differences
    pre_data = pre_post[pre_post['technique_clean'] == 'Pre-Partitioning']
    post_data = pre_post[pre_post['technique_clean'] == 'Post-Partitioning']
    
    if len(pre_data) > 0 and len(post_data) > 0:
        time_improvement = ((post_data['time_sec'].mean() - pre_data['time_sec'].mean()) / 
                           post_data['time_sec'].mean() * 100)
        error_improvement = ((post_data['error_rate'].mean() - pre_data['error_rate'].mean()) / 
                            (post_data['error_rate'].mean() + 1e-10) * 100)
        
        print(f"\nTime improvement (Pre vs Post): {time_improvement:.2f}%")
        print(f"  Pre-Partitioning is {'FASTER' if time_improvement < 0 else 'SLOWER'}")
        print(f"Error improvement (Pre vs Post): {error_improvement:.2f}%")
        print(f"  Pre-Partitioning has {'LOWER' if error_improvement < 0 else 'HIGHER'} error")

# Per-algorithm analysis
print("\n2. PER-ALGORITHM ANALYSIS")
print("-"*80)
for algo in df_complete['algorithm_clean'].unique():
    algo_data = df_complete[df_complete['algorithm_clean'] == algo]
    algo_prepost = algo_data[algo_data['technique_clean'].isin(['Pre-Partitioning', 'Post-Partitioning'])]
    
    if len(algo_prepost) > 0:
        print(f"\n{algo}:")
        summary = algo_prepost.groupby('technique_clean').agg({
            'time_sec': ['mean', 'std', 'count'],
            'error_rate': ['mean', 'std']
        }).round(4)
        print(summary)
        
        pre = algo_prepost[algo_prepost['technique_clean'] == 'Pre-Partitioning']
        post = algo_prepost[algo_prepost['technique_clean'] == 'Post-Partitioning']
        
        if len(pre) > 0 and len(post) > 0:
            time_diff = ((post['time_sec'].mean() - pre['time_sec'].mean()) / 
                        post['time_sec'].mean() * 100)
            error_diff = ((post['error_rate'].mean() - pre['error_rate'].mean()) / 
                         (post['error_rate'].mean() + 1e-10) * 100)
            print(f"  Time: Pre is {abs(time_diff):.1f}% {'faster' if time_diff < 0 else 'slower'}")
            print(f"  Error: Pre has {abs(error_diff):.1f}% {'lower' if error_diff < 0 else 'higher'} error")

# Scaling analysis
print("\n3. SCALING WITH PROBLEM SIZE")
print("-"*80)
pre_post_complete = df_complete[df_complete['technique_clean'].isin(['Pre-Partitioning', 'Post-Partitioning'])]
if len(pre_post_complete) > 0:
    qubit_bins = pd.cut(pre_post_complete['n_qubits'], bins=[0, 10, 20, 50, 100])
    scaling = pre_post_complete.groupby(['technique_clean', qubit_bins]).agg({
        'time_sec': 'mean',
        'error_rate': 'mean'
    }).round(4)
    print(scaling)

# ============= GENERATE PLOTS =============
print("\n" + "="*80)
print("GENERATING PLOTS")
print("="*80)

# # Plot 1: Overall Runtime Comparison
# fig, ax = plt.subplots(figsize=(10, 6))
pre_post_plot = df_complete[df_complete['technique_clean'].isin(['Pre-Partitioning', 'Post-Partitioning'])]
# if len(pre_post_plot) > 0:
#     sns.boxplot(data=pre_post_plot, x='technique_clean', y='time_sec', ax=ax, 
#                 palette=['#2ecc71', '#e74c3c'])
#     sns.stripplot(data=pre_post_plot, x='technique_clean', y='time_sec', 
#                   color='black', alpha=0.3, size=3, ax=ax)
#     ax.set_xlabel('Technique', fontweight='bold')
#     ax.set_ylabel('Runtime (seconds)', fontweight='bold')
#     #ax.set_title('Runtime Comparison: Pre vs Post Partitioning', fontweight='bold')
#     ax.grid(axis='y', alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/01_overall_runtime_comparison.png')
#     plt.close()
#     print("✓ Saved: 01_overall_runtime_comparison.png")

# # Plot 2: Overall Accuracy Comparison (using error rate)
# fig, ax = plt.subplots(figsize=(10, 6))
# if len(pre_post_plot) > 0:
#     # Filter out extreme outliers for better visualization
#     q99 = pre_post_plot['error_rate'].quantile(0.99)
#     plot_data = pre_post_plot[pre_post_plot['error_rate'] <= q99]
    
#     sns.boxplot(data=plot_data, x='technique_clean', y='error_rate', ax=ax,
#                 palette=['#2ecc71', '#e74c3c'])
#     sns.stripplot(data=plot_data, x='technique_clean', y='error_rate',
#                   color='black', alpha=0.3, size=3, ax=ax)
#     ax.set_xlabel('Technique', fontweight='bold')
#     ax.set_ylabel('Error Rate', fontweight='bold')
#     #ax.set_title('Accuracy Comparison: Pre vs Post Partitioning', fontweight='bold')
#     ax.grid(axis='y', alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/02_overall_accuracy_comparison.png')
#     plt.close()
#     print("✓ Saved: 02_overall_accuracy_comparison.png")

# # Plot 3: Per-Algorithm Runtime Comparison
# fig, ax = plt.subplots(figsize=(12, 6))
# algo_pre_post = df_complete[df_complete['technique_clean'].isin(['Pre-Partitioning', 'Post-Partitioning'])]
# if len(algo_pre_post) > 0:
#     sns.boxplot(data=algo_pre_post, x='algorithm_clean', y='time_sec', 
#                 hue='technique_clean', ax=ax, palette=['#2ecc71', '#e74c3c'])
#     ax.set_xlabel('Algorithm', fontweight='bold')
#     ax.set_ylabel('Runtime (seconds)', fontweight='bold')
#     #ax.set_title('Runtime Comparison by Algorithm: Pre vs Post Partitioning', fontweight='bold')
#     ax.legend(title='Technique', loc='upper right')
#     ax.grid(axis='y', alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/03_per_algorithm_runtime.png')
#     plt.close()
#     print("✓ Saved: 03_per_algorithm_runtime.png")

# # Plot 4: Per-Algorithm Accuracy Comparison
# fig, ax = plt.subplots(figsize=(12, 6))
# if len(algo_pre_post) > 0:
#     # Filter outliers per algorithm
#     plot_data = algo_pre_post.copy()
#     for algo in plot_data['algorithm_clean'].unique():
#         q99 = plot_data[plot_data['algorithm_clean'] == algo]['error_rate'].quantile(0.99)
#         plot_data = plot_data[~((plot_data['algorithm_clean'] == algo) & 
#                                 (plot_data['error_rate'] > q99))]
    
#     sns.boxplot(data=plot_data, x='algorithm_clean', y='error_rate',
#                 hue='technique_clean', ax=ax, palette=['#2ecc71', '#e74c3c'])
#     ax.set_xlabel('Algorithm', fontweight='bold')
#     ax.set_ylabel('Error Rate', fontweight='bold')
#     #ax.set_title('Accuracy Comparison by Algorithm: Pre vs Post Partitioning', fontweight='bold')
#     ax.legend(title='Technique', loc='upper right')
#     ax.grid(axis='y', alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/04_per_algorithm_accuracy.png')
#     plt.close()
#     print("✓ Saved: 04_per_algorithm_accuracy.png")

# Plot 5: Runtime Scaling with Problem Size
def compute_binned_stats(series_n_qubits, series_time, bins):
    """
    Compute mean, std, count for each bin in `bins`.
    Returns arrays (means, stds, counts) of length len(bins)-1
    where bins are interpreted as (bins[i], bins[i+1]] except the first bin
    which includes left edge.
    """
    n_bins = len(bins) - 1
    means = np.full(n_bins, np.nan)
    stds = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)

    for i in range(n_bins):
        left = bins[i]
        right = bins[i + 1]
        if i == 0:
            # include left edge for first bin
            mask = (series_n_qubits >= left) & (series_n_qubits <= right)
        else:
            mask = (series_n_qubits > left) & (series_n_qubits <= right)

        vals = series_time[mask]
        if len(vals) > 0:
            counts[i] = len(vals)
            means[i] = vals.mean()
            # if only one sample, std should be 0 (or nan); we'll use ddof=0 to give 0
            stds[i] = vals.std(ddof=0)
        # else leave nan / zero

    return means, stds, counts

def make_runtime_scaling_plots(df,
                               output_dir="paper_figures",
                               techniques=None,
                               bins=None,
                               save_combined=True,
                               save_per_algo=True):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if techniques is None:
        techniques = ["Pre-Partitioning", "Post-Partitioning"]#, "Distribution Only"]

    if bins is None:
        bins = [0, 10, 20, 30, 50, 100]

    bin_centers = np.array([(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)])

    # --- Combined plot (all algorithms together) ---
    if save_combined:
        fig, ax = plt.subplots(figsize=(10, 6))
        any_plotted = False
        for technique in techniques:
            data = df[df["technique_clean"] == technique]
            if data.empty:
                # skip technique with no rows at all
                continue

            means, stds, counts = compute_binned_stats(data["n_qubits"], data["time_sec"], bins)
            valid = counts > 0
            if valid.any():
                any_plotted = True
                ax.errorbar(
                    bin_centers[valid],
                    means[valid],
                    yerr=stds[valid],
                    marker="o",
                    linestyle="-",         # connect points with a line
                    linewidth=2,
                    markersize=8,
                    capsize=6,
                    elinewidth=1.5,
                    capthick=1.5,
                    label=technique,
                    alpha=0.85
                )
        if any_plotted:
            ax.set_xlabel("Number of Qubits", fontweight="bold")
            ax.set_ylabel("Mean Runtime (seconds)", fontweight="bold")
            #ax.set_title("Runtime Scaling: Pre vs Post Partitioning", fontweight="bold")
            ax.legend()
            ax.grid(alpha=0.3, linestyle="--")
            fig.tight_layout()
            out = f"{output_dir}/05_runtime_scaling.png"
            fig.savefig(out)
            plt.close(fig)
            print(f"✓ Saved: {out}")
        else:
            plt.close(fig)
            print("[WARN] No data plotted for combined plot (no rows for specified techniques).")

    # --- Per-algorithm plots ---
    if save_per_algo:
        algorithms = df["algorithm"].unique()
        for algo_name in algorithms:
            algo_df = df[df["algorithm"] == algo_name]
            if algo_df.empty:
                print(f"[WARN] No data for algorithm {algo_name}")
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            any_plotted = False
            for technique in techniques:
                data = algo_df[algo_df["technique_clean"] == technique]
                if data.empty:
                    # skip technique with no rows for this algorithm
                    continue

                means, stds, counts = compute_binned_stats(data["n_qubits"], data["time_sec"], bins)
                valid = counts > 0
                if valid.any():
                    any_plotted = True
                    ax.errorbar(
                        bin_centers[valid],
                        means[valid],
                        yerr=stds[valid],
                        marker="o",
                        linestyle="-",      # connect points with a line
                        linewidth=2,
                        markersize=8,
                        capsize=6,
                        elinewidth=1.5,
                        capthick=1.5,
                        label=technique,
                        alpha=0.85
                    )

            if any_plotted:
                ax.set_xlabel("Number of Qubits", fontweight="bold")
                ax.set_ylabel("Mean Runtime (seconds)", fontweight="bold")
                ax.set_title(f"Runtime Scaling for {algo_name}", fontweight="bold")
                ax.legend()
                ax.grid(alpha=0.3, linestyle="--")
                fig.tight_layout()
                save_path = f"{output_dir}/05_alg_{algo_name}.png"
                fig.savefig(save_path)
                plt.close(fig)
                print(f"✓ Saved: 05_alg_{algo_name}.png")
            else:
                plt.close(fig)
                print(f"[WARN] No data to plot for algorithm {algo_name} with specified techniques.")

make_runtime_scaling_plots(df, output_dir="paper_figures")
    
# Plot 6: Accuracy Scaling with Problem Size
def make_accuracy_scaling_plots(df,
                               output_dir="paper_figures",
                               techniques=None,
                               bins=None,
                               save_combined=True,
                               save_per_algo=True):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if techniques is None:
        techniques = ["Pre-Partitioning", "Post-Partitioning", "Distribution Only"]

    if bins is None:
        bins = [0, 10, 20, 30, 50, 100]

    bin_centers = np.array([(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)])

    # --- Combined plot (all algorithms together) ---
    if save_combined:
        fig, ax = plt.subplots(figsize=(10, 6))
        any_plotted = False
        for technique in techniques:
            data = df[df["technique_clean"] == technique]
            if data.empty:
                # skip technique with no rows at all
                continue

            means, stds, counts = compute_binned_stats(data["n_qubits"], data["error_rate"], bins)
            valid = counts > 0
            if valid.any():
                any_plotted = True
                ax.errorbar(
                    bin_centers[valid],
                    means[valid],
                    yerr=stds[valid],
                    marker="o",
                    linestyle="-",         # connect points with a line
                    linewidth=2,
                    markersize=8,
                    capsize=6,
                    elinewidth=1.5,
                    capthick=1.5,
                    label=technique,
                    alpha=0.85
                )
        if any_plotted:
            ax.set_xlabel("Number of Qubits", fontweight="bold")
            ax.set_ylabel("Distance from Reconstructed value", fontweight="bold")
            #ax.set_title("Accuracy Scaling: Pre vs Post Partitioning", fontweight="bold")
            ax.legend()
            ax.grid(alpha=0.3, linestyle="--")
            fig.tight_layout()
            out = f"{output_dir}/06_accuracy_scaling.png"
            fig.savefig(out)
            plt.close(fig)
            print(f"✓ Saved: {out}")
        else:
            plt.close(fig)
            print("[WARN] No data plotted for combined plot (no rows for specified techniques).")

    # --- Per-algorithm plots ---
    if save_per_algo:
        algorithms = df["algorithm"].unique()
        for algo_name in algorithms:
            algo_df = df[df["algorithm"] == algo_name]
            if algo_df.empty:
                print(f"[WARN] No data for algorithm {algo_name}")
                continue

            fig, ax = plt.subplots(figsize=(10, 6))
            any_plotted = False
            for technique in techniques:
                data = algo_df[algo_df["technique_clean"] == technique]
                if data.empty:
                    # skip technique with no rows for this algorithm
                    continue

                means, stds, counts = compute_binned_stats(data["n_qubits"], data["error_rate"], bins)
                valid = counts > 0
                if valid.any():
                    any_plotted = True
                    ax.errorbar(
                        bin_centers[valid],
                        means[valid],
                        yerr=stds[valid],
                        marker="o",
                        linestyle="-",      # connect points with a line
                        linewidth=2,
                        markersize=8,
                        capsize=6,
                        elinewidth=1.5,
                        capthick=1.5,
                        label=technique,
                        alpha=0.85
                    )

            if any_plotted:
                ax.set_xlabel("Number of Qubits", fontweight="bold")
                ax.set_ylabel("Distance from Reconstructed value", fontweight="bold")
                ax.set_title(f"Accuracy Scaling for {algo_name}", fontweight="bold")
                ax.legend()
                ax.grid(alpha=0.3, linestyle="--")
                fig.tight_layout()
                save_path = f"{output_dir}/06_alg_{algo_name}.png"
                fig.savefig(save_path)
                plt.close(fig)
                print(f"✓ Saved: 06_alg_{algo_name}.png")
            else:
                plt.close(fig)
                print(f"[WARN] No data to plot for algorithm {algo_name} with specified techniques.")

make_accuracy_scaling_plots(df, output_dir="paper_figures")

# # Plot 7: All Techniques Comparison - Runtime
# fig, ax = plt.subplots(figsize=(12, 6))
# technique_order = ['Pre-Partitioning', 'Post-Partitioning', 'Pre-Opt Only', 'Distribution Only']
# plot_data = df_complete[df_complete['technique_clean'].isin(technique_order)]
# if len(plot_data) > 0:
#     sns.violinplot(data=plot_data, x='technique_clean', y='time_sec',
#                    order=technique_order, ax=ax, palette='Set2')
#     ax.set_xlabel('Technique', fontweight='bold')
#     ax.set_ylabel('Runtime (seconds)', fontweight='bold')
#     #ax.set_title('Runtime Comparison: All Techniques', fontweight='bold')
#     ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
#     ax.grid(axis='y', alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/07_all_techniques_runtime.png')
#     plt.close()
#     print("✓ Saved: 07_all_techniques_runtime.png")

# # Plot 8: All Techniques Comparison - Accuracy
# fig, ax = plt.subplots(figsize=(12, 6))
# plot_data_filtered = plot_data[plot_data['error_rate'] <= plot_data['error_rate'].quantile(0.95)]
# if len(plot_data_filtered) > 0:
#     sns.violinplot(data=plot_data_filtered, x='technique_clean', y='error_rate',
#                    order=technique_order, ax=ax, palette='Set2')
#     ax.set_xlabel('Technique', fontweight='bold')
#     ax.set_ylabel('Error Rate', fontweight='bold')
#     #ax.set_title('Accuracy Comparison: All Techniques', fontweight='bold')
#     ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
#     ax.grid(axis='y', alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/08_all_techniques_accuracy.png')
#     plt.close()
#     print("✓ Saved: 08_all_techniques_accuracy.png")

# # Plot 9: Heatmap of Mean Runtime by Algorithm and Technique
# fig, ax = plt.subplots(figsize=(10, 6))
# pivot_runtime = pre_post_plot.groupby(['algorithm_clean', 'technique_clean'])['time_sec'].mean().unstack()
# if not pivot_runtime.empty:
#     sns.heatmap(pivot_runtime, annot=True, fmt='.2f', cmap='RdYlGn_r', ax=ax,
#                 cbar_kws={'label': 'Mean Runtime (s)'})
#     ax.set_xlabel('Technique', fontweight='bold')
#     ax.set_ylabel('Algorithm', fontweight='bold')
#     #ax.set_title('Mean Runtime Heatmap by Algorithm and Technique', fontweight='bold')
#     plt.tight_layout()
#     plt.savefig('paper_figures/09_runtime_heatmap.png')
#     plt.close()
#     print("✓ Saved: 09_runtime_heatmap.png")

# # Plot 10: Heatmap of Mean Error Rate by Algorithm and Technique
# fig, ax = plt.subplots(figsize=(10, 6))
# # Filter outliers before creating pivot
# filtered_data = pre_post_plot[pre_post_plot['error_rate'] <= pre_post_plot['error_rate'].quantile(0.95)]
# pivot_error = filtered_data.groupby(['algorithm_clean', 'technique_clean'])['error_rate'].mean().unstack()
# if not pivot_error.empty:
#     sns.heatmap(pivot_error, annot=True, fmt='.2e', cmap='RdYlGn', ax=ax,
#                 cbar_kws={'label': 'Mean Error Rate'})
#     ax.set_xlabel('Technique', fontweight='bold')
#     ax.set_ylabel('Algorithm', fontweight='bold')
#     #ax.set_title('Mean Error Rate Heatmap by Algorithm and Technique', fontweight='bold')
#     plt.tight_layout()
#     plt.savefig('paper_figures/10_error_heatmap.png')
#     plt.close()
#     print("✓ Saved: 10_error_heatmap.png")

# # Plot 11: Scatter - Runtime vs Accuracy Trade-off
# fig, ax = plt.subplots(figsize=(10, 6))
# scatter_data = pre_post_plot[pre_post_plot['error_rate'] <= pre_post_plot['error_rate'].quantile(0.95)]
# if len(scatter_data) > 0:
#     for technique in ['Pre-Partitioning', 'Post-Partitioning']:
#         data = scatter_data[scatter_data['technique_clean'] == technique]
#         ax.scatter(data['time_sec'], data['error_rate'], 
#                   label=technique, alpha=0.6, s=50)
    
#     ax.set_xlabel('Runtime (seconds)', fontweight='bold')
#     ax.set_ylabel('Error Rate', fontweight='bold')
#     #ax.set_title('Runtime vs Accuracy Trade-off', fontweight='bold')
#     ax.legend()
#     ax.grid(alpha=0.3, linestyle='--')
#     plt.tight_layout()
#     plt.savefig('paper_figures/11_runtime_accuracy_tradeoff.png')
#     plt.close()
#     print("✓ Saved: 11_runtime_accuracy_tradeoff.png")

# Plot 12: Individual Algorithm Detailed View (4-panel)
algorithms = df_complete['algorithm_clean'].unique()
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, algo in enumerate(algorithms[:4]):
    ax = axes[idx]
    algo_data = pre_post_plot[pre_post_plot['algorithm_clean'] == algo]
    
    if len(algo_data) > 0:
        # Create grouped bar plot
        summary = algo_data.groupby('technique_clean').agg({
            'time_sec': 'mean',
            'error_rate': 'mean'
        }).reset_index()
        
        x = np.arange(len(summary))
        width = 0.35
        
        ax2 = ax.twinx()
        
        bars1 = ax.bar(x - width/2, summary['time_sec'], width, 
                      label='Runtime', color='#3498db', alpha=0.8)
        bars2 = ax2.bar(x + width/2, summary['error_rate'], width,
                       label='Error Rate', color='#e74c3c', alpha=0.8)
        
        # ax.set_xlabel('Technique', fontweight='bold')
        ax.set_ylabel('Runtime (seconds)', fontweight='bold', color='#3498db')
        ax2.set_ylabel('Error Rate', fontweight='bold', color='#e74c3c')
        ax.set_title(f'{algo}', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(summary['technique_clean'], rotation=15, ha='right')
        ax.tick_params(axis='y', labelcolor='#3498db')
        ax2.tick_params(axis='y', labelcolor='#e74c3c')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

fig.tight_layout()
plt.savefig('paper_figures/12_algorithm_detailed_view.png')
plt.close()
print("✓ Saved: 12_algorithm_detailed_view.png")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)


# ==== TABLES ====

VALID = {'1_post_partitioning', '2_pre_partitioning'}

# ------------------------------------------------------------
# Load
# ------------------------------------------------------------
def load_data(path="data.csv"):
    df = pd.read_csv(path)

    # enforce numeric types
    df["time_sec"] = pd.to_numeric(df["time_sec"], errors="coerce")
    df["error_rate"] = pd.to_numeric(df["error_rate"], errors="coerce")
    df["n_qubits"] = pd.to_numeric(df["n_qubits"], errors="coerce")

    # keep only Post + Pre partitioning
    df = df[df["technique"].isin(VALID)].copy()

    # human-readable names
    df["technique_readable"] = df["technique"].map(technique_mapping)

    return df


# ------------------------------------------------------------
# Table 1: Best per algorithm (runtime + accuracy)
# ------------------------------------------------------------
def build_algorithm_tables(df):
    algo_groups = df.groupby("algorithm")

    rows_time = []
    rows_acc = []

    for algo, g in algo_groups:

        # ----- Runtime -----
        runtime_stats = g.groupby("technique_readable")["time_sec"].median().dropna()
        if len(runtime_stats) >= 2:
            best_t = runtime_stats.idxmin()
            other_t = runtime_stats.drop(best_t).idxmin()
            rows_time.append({
                "algorithm": algo,
                "best time technique (best/other)":
                    f"{best_t} ({runtime_stats[best_t]:.4f}/{runtime_stats[other_t]:.4f})"
            })

        # ----- Accuracy -----
        acc_stats = g.groupby("technique_readable")["error_rate"].median().dropna()
        if len(acc_stats) >= 2:
            best_a = acc_stats.idxmin()
            other_a = acc_stats.drop(best_a).idxmin()
            rows_acc.append({
                "algorithm": algo,
                "best accuracy technique (best/other)":
                    f"{best_a} ({acc_stats[best_a]:.4f}/{acc_stats[other_a]:.4f})"
            })

    time_df = pd.DataFrame(rows_time)
    acc_df = pd.DataFrame(rows_acc)

    time_df.to_csv("paper_figures/algorithm_best_time.csv", index=False)
    acc_df.to_csv("paper_figures/algorithm_best_accuracy.csv", index=False)

    return time_df, acc_df


# ------------------------------------------------------------
# Table 2: Scaling with qubit range
# ------------------------------------------------------------
def build_scaling_tables(df, bin_size=5):
    df = df.copy()

    # define qubit bins
    max_q = int(df["n_qubits"].max())
    bins = list(range(0, max_q + bin_size, bin_size))
    labels = [f"{bins[i]+1}-{bins[i+1]}" for i in range(len(bins)-1)]
    df["qubit_range"] = pd.cut(df["n_qubits"], bins=bins, labels=labels, include_lowest=True)

    rows_runtime = []
    rows_acc = []

    for qr, g in df.groupby("qubit_range"):
        if g.empty:
            continue

        # runtime winners
        rstats = g.groupby("technique_readable")["time_sec"].median().dropna()
        if len(rstats) >= 1:
            rows_runtime.append({
                "qubit range": qr,
                "best technique (runtime)": rstats.idxmin()
            })

        # accuracy winners
        astats = g.groupby("technique_readable")["error_rate"].median().dropna()
        if len(astats) >= 1:
            rows_acc.append({
                "qubit range": qr,
                "best technique (accuracy)": astats.idxmin()
            })

    runtime_df = pd.DataFrame(rows_runtime)
    acc_df = pd.DataFrame(rows_acc)

    runtime_df.to_csv("paper_figures/runtime_scaling.csv", index=False)
    acc_df.to_csv("paper_figures/accuracy_scaling.csv", index=False)

    return runtime_df, acc_df


# ------------------------------------------------------------
# Wrapper
# ------------------------------------------------------------
def build_all_tables(path="data.csv"):
    df = load_data(path)
    t1, t2 = build_algorithm_tables(df)
    s1, s2 = build_scaling_tables(df)
    return {
        "algorithm_best_time": t1,
        "algorithm_best_accuracy": t2,
        "runtime_scaling": s1,
        "accuracy_scaling": s2,
    }

build_all_tables('cutting_results_all.csv')