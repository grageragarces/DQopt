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

# Load data - handle inconsistent number of columns
df = pd.read_csv('cutting_results_all.csv', on_bad_lines='warn')

# Validate data
if df.empty:
    raise ValueError("CSV file is empty or could not be read")

print(f"Loaded {len(df)} rows from CSV")
print(f"Columns: {df.columns.tolist()}")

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
    'dj': 'Deutsch-Jozsa',
    'qft': 'QFT',
    'portfoliovqe': 'Portfolio VQE',
    'qaoa': 'QAOA'
}
df['algorithm_clean'] = df['algorithm'].map(algo_mapping)

# Filter out rows with missing critical data
df_complete = df[df['time_sec'].notna() & df['error_rate'].notna()].copy()

print(f"After filtering for complete data: {len(df_complete)} rows")
print(f"Unique techniques: {df_complete['technique_clean'].unique()}")
print(f"Unique algorithms: {df_complete['algorithm_clean'].unique()}")

pre_post_plot = df_complete[df_complete['technique_clean'].isin(['Pre-Partitioning', 'Post-Partitioning'])]

# Define qubit bins for all plots
qubit_bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]

# Plot 5: Runtime Scaling with Problem Size (Number of Qubits)
def compute_binned_stats(series_n_qubits, series_time, bins):
    """Compute median and bootstrapped standard error for binned data."""
    result = []
    for i in range(len(bins)-1):
        mask = (series_n_qubits >= bins[i]) & (series_n_qubits < bins[i+1])
        subset = series_time[mask].dropna()
        if len(subset) >= 3:  # Need at least 3 points for bootstrap
            median_val = subset.median()
            # Bootstrap confidence interval for median
            bootstrap_medians = [
                np.median(np.random.choice(subset, len(subset), replace=True)) 
                for _ in range(1000)
            ]
            se = np.std(bootstrap_medians)
            result.append({
                'bin_center': (bins[i] + bins[i+1]) / 2,
                'median': median_val,
                'se': se
            })
        elif len(subset) > 0:  # Fallback for small samples
            result.append({
                'bin_center': (bins[i] + bins[i+1]) / 2,
                'median': subset.median(),
                'se': 0  # No error bar for very small samples
            })
    return pd.DataFrame(result)

fig, ax = plt.subplots(figsize=(10, 6))
if len(pre_post_plot) > 0:
    for technique in ['Pre-Partitioning', 'Post-Partitioning', 'Distribution Only']:
        tech_data = df_complete[df_complete['technique_clean'] == technique]
        if len(tech_data) > 0:
            stats = compute_binned_stats(tech_data['n_qubits'], tech_data['time_sec'], qubit_bins)
            if len(stats) > 0:
                ax.errorbar(stats['bin_center'], stats['median'], 
                           yerr=stats['se'],
                           label=technique, marker='o', capsize=5, capthick=2, 
                           linewidth=2, markersize=8, alpha=0.8)
    
    ax.set_xlabel('Number of Qubits', fontweight='bold')
    ax.set_ylabel('Execution Time (seconds)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('paper_figures/05_runtime_scaling.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 05_runtime_scaling.png")

# Plot 5 (per algorithm): Runtime Scaling per Algorithm
algorithms = df_complete['algorithm_clean'].unique()
if len(algorithms) == 0:
    print("Warning: No algorithms found in data")
    algorithms = []

for algo in algorithms:
    fig, ax = plt.subplots(figsize=(8, 5))
    algo_data = df_complete[df_complete['algorithm_clean'] == algo]
    
    for technique in ['Pre-Partitioning', 'Post-Partitioning']:
        tech_data = algo_data[algo_data['technique_clean'] == technique]
        if len(tech_data) > 0:
            stats = compute_binned_stats(tech_data['n_qubits'], tech_data['time_sec'], qubit_bins)
            if len(stats) > 0:
                ax.errorbar(stats['bin_center'], stats['median'], 
                           yerr=stats['se'],
                           label=technique, marker='o', capsize=5, capthick=2,
                           linewidth=2, markersize=8, alpha=0.8)
    
    ax.set_xlabel('Number of Qubits', fontweight='bold')
    ax.set_ylabel('Execution Time (seconds)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    algo_name = algo.lower().replace(' ', '').replace('-', '')
    plt.savefig(f'paper_figures/05_alg_{algo_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: 05_alg_{algo_name}.png")

# Plot 6: Accuracy Scaling with Problem Size (Error Rate vs Number of Qubits)
# WITH ERROR BARS VERSION
def compute_binned_stats_error(series_n_qubits, series_error, bins):
    """Compute median and bootstrapped standard error for binned error data."""
    result = []
    for i in range(len(bins)-1):
        mask = (series_n_qubits >= bins[i]) & (series_n_qubits < bins[i+1])
        subset = series_error[mask].dropna()
        if len(subset) >= 3:  # Need at least 3 points for bootstrap
            median_val = subset.median()
            # Bootstrap confidence interval for median
            bootstrap_medians = [
                np.median(np.random.choice(subset, len(subset), replace=True)) 
                for _ in range(1000)
            ]
            se = np.std(bootstrap_medians)
            result.append({
                'bin_center': (bins[i] + bins[i+1]) / 2,
                'median': median_val,
                'se': se
            })
        elif len(subset) > 0:  # Fallback for small samples
            result.append({
                'bin_center': (bins[i] + bins[i+1]) / 2,
                'median': subset.median(),
                'se': 0  # No error bar for very small samples
            })
    return pd.DataFrame(result)

fig, ax = plt.subplots(figsize=(10, 6))
if len(pre_post_plot) > 0:
    for technique in ['Pre-Partitioning', 'Post-Partitioning', 'Distribution Only']:
        tech_data = df_complete[df_complete['technique_clean'] == technique]
        if len(tech_data) > 0:
            stats = compute_binned_stats_error(tech_data['n_qubits'], tech_data['error_rate'], qubit_bins)
            if len(stats) > 0:
                ax.errorbar(stats['bin_center'], stats['median'], 
                           yerr=stats['se'],
                           label=technique, marker='o', capsize=5, capthick=2,
                           linewidth=2, markersize=8, alpha=0.8)
    
    ax.set_xlabel('Number of Qubits', fontweight='bold')
    ax.set_ylabel('Error Rate (Distance from Baseline)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('paper_figures/06_accuracy_scaling.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 06_accuracy_scaling.png")

# Plot 6 (per algorithm): Accuracy Scaling per Algorithm
for algo in algorithms:
    fig, ax = plt.subplots(figsize=(8, 5))
    algo_data = df_complete[df_complete['algorithm_clean'] == algo]
    
    for technique in ['Pre-Partitioning', 'Post-Partitioning', 'Distribution Only']:
        tech_data = algo_data[algo_data['technique_clean'] == technique]
        if len(tech_data) > 0:
            stats = compute_binned_stats_error(tech_data['n_qubits'], tech_data['error_rate'], qubit_bins)
            if len(stats) > 0:
                ax.errorbar(stats['bin_center'], stats['median'], 
                           yerr=stats['se'],
                           label=technique, marker='o', capsize=5, capthick=2,
                           linewidth=2, markersize=8, alpha=0.8)
    
    ax.set_xlabel('Number of Qubits', fontweight='bold')
    ax.set_ylabel('Error Rate (Distance from Baseline)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    algo_name = algo.lower().replace(' ', '').replace('-', '')
    plt.savefig(f'paper_figures/06_alg_{algo_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: 06_alg_{algo_name}.png")

# Plot 12: Individual Algorithm Detailed View (4-panel comparison)
algorithms_list = ['Deutsch-Jozsa', 'QFT', 'Portfolio VQE', 'QAOA']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, algo in enumerate(algorithms_list):
    ax = axes[idx]
    algo_data = pre_post_plot[pre_post_plot['algorithm_clean'] == algo]
    
    if len(algo_data) > 0:
        # Create grouped bar plot
        summary = algo_data.groupby('technique_clean').agg({
            'time_sec': 'median',
            'error_rate': 'median'
        }).reset_index()
        
        x = np.arange(len(summary))
        width = 0.35
        
        ax2 = ax.twinx()
        
        bars1 = ax.bar(x - width/2, summary['time_sec'], width, 
                      label='Execution Time', color='#3498db', alpha=0.8)
        bars2 = ax2.bar(x + width/2, summary['error_rate'], width,
                       label='Error Rate', color='#e74c3c', alpha=0.8)
        
        ax.set_ylabel('Execution Time (seconds)', fontweight='bold', color='#3498db')
        ax2.set_ylabel('Error Rate (Distance from Baseline)', fontweight='bold', color='#e74c3c')
        ax.set_title(f'{algo}', fontweight='bold', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(summary['technique_clean'], rotation=15, ha='right')
        ax.tick_params(axis='y', labelcolor='#3498db')
        ax2.tick_params(axis='y', labelcolor='#e74c3c')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

fig.tight_layout()
plt.savefig('paper_figures/12_algorithm_detailed_view.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 12_algorithm_detailed_view.png")

print("\n" + "="*80)
print("ANALYSIS COMPLETE - All figures generated with error bars")
print("="*80)


# ==== TABLES ====
VALID = {'1_post_partitioning', '2_pre_partitioning'}

def load_data(path="cutting_results_all.csv"):
    df = pd.read_csv(path, on_bad_lines='warn')
    df["time_sec"] = pd.to_numeric(df["time_sec"], errors="coerce")
    df["error_rate"] = pd.to_numeric(df["error_rate"], errors="coerce")
    df["n_qubits"] = pd.to_numeric(df["n_qubits"], errors="coerce")
    df = df[df["technique"].isin(VALID)].copy()
    df["technique_readable"] = df["technique"].map(technique_mapping)
    return df

def build_algorithm_tables(df):
    algo_groups = df.groupby("algorithm")
    rows_time = []
    rows_acc = []

    for algo, g in algo_groups:
        runtime_stats = g.groupby("technique_readable")["time_sec"].median().dropna()
        if len(runtime_stats) >= 2:
            best_t = runtime_stats.idxmin()
            other_t = runtime_stats.drop(best_t).idxmin()
            rows_time.append({
                "algorithm": algo,
                "best time technique (best/other)":
                    f"{best_t} ({runtime_stats[best_t]:.4f}/{runtime_stats[other_t]:.4f})"
            })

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

def build_scaling_tables(df, bin_size=5):
    df = df.copy()
    max_q = int(df["n_qubits"].max())
    bins = list(range(0, max_q + bin_size, bin_size))
    labels = [f"{bins[i]+1}-{bins[i+1]}" for i in range(len(bins)-1)]
    df["qubit_range"] = pd.cut(df["n_qubits"], bins=bins, labels=labels, include_lowest=True)

    rows_runtime = []
    rows_acc = []

    for qr, g in df.groupby("qubit_range"):
        if g.empty:
            continue
        rstats = g.groupby("technique_readable")["time_sec"].median().dropna()
        if len(rstats) >= 1:
            rows_runtime.append({
                "qubit range": qr,
                "best technique (runtime)": rstats.idxmin()
            })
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

def build_all_tables(path="cutting_results_all.csv"):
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