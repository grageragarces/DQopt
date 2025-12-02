"""
Publication-Quality Visualization Script for DQC Optimization Paper
Handles missing baseline data by using alternative reference strategies

Usage:
    python generate_plots_final.py cutting_results_all.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
import sys

# Publication style
plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

COLORS = {
    '1_post_partitioning': '#2E86AB',
    '2_pre_partitioning': '#A23B72',
    '3_only_preopt': '#808080',
    '4_only_distribution': '#F18F01'
}

LABELS = {
    '1_post_partitioning': 'Post-Partition Opt.',
    '2_pre_partitioning': 'Pre-Partition Opt.',
    '3_only_preopt': 'Baseline (No Dist.)',
    '4_only_distribution': 'Only Distribution'
}

TECHS = ["1_post_partitioning", "2_pre_partitioning", "4_only_distribution"]


def load_and_prepare_data(csv_path):
    """Load and prepare data"""
    print(f"   Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    
    if 'test_id' not in df.columns and 'technique' in df.columns:
        df['test_id'] = df['technique']
    
    df = df.dropna(subset=["qasm_file", "qubits_orig"])
    
    for col in ["time_sec", "reconstructed_val", "exact_val", "qubits_orig"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"   ✓ {len(df)} experiments")
    print(f"   ✓ Techniques: {sorted(df['test_id'].unique())}")
    print(f"   ✓ Qubit range: {int(df['qubits_orig'].min())}-{int(df['qubits_orig'].max())}")
    
    return df


def compute_metrics_no_baseline(df):
    """
    Compute metrics WITHOUT using baseline as reference.
    Instead, compare techniques directly using their own values.
    """
    print("\n   📊 Computing metrics (direct comparison, no baseline)...")
    
    results = []
    
    for tid in TECHS:
        sub = df[(df["test_id"] == tid) & 
                 df["reconstructed_val"].notna() & 
                 np.isfinite(df.get("time_sec", np.nan)) &
                 (df["time_sec"] > 0)].copy()
        
        if sub.empty:
            print(f"   ⚠ No data for {tid}")
            continue
        
        # Simple metrics without baseline reference
        # Use reconstructed_val magnitude as proxy for "quality"
        # This is less ideal but works when baseline is missing
        sub["quality"] = sub["reconstructed_val"].abs()
        sub["efficiency"] = sub["quality"] / (sub["time_sec"] + 1e-12)
        
        # Group by qubit count
        grouped = sub.groupby("qubits_orig").agg({
            'quality': 'mean',
            'time_sec': 'mean',
            'efficiency': 'mean',
            'reconstructed_val': 'mean'
        }).reset_index()
        grouped['technique'] = tid
        
        results.append(grouped)
        print(f"   ✓ {tid}: {len(sub)} experiments")
    
    if not results:
        raise ValueError("No valid data found!")
    
    metrics_df = pd.concat(results, ignore_index=True)
    
    # Add normalized metrics for better comparison
    for metric in ['quality', 'time_sec', 'efficiency']:
        if metric in metrics_df.columns:
            max_val = metrics_df[metric].max()
            if max_val > 0:
                metrics_df[f'{metric}_norm'] = metrics_df[metric] / max_val
    
    return metrics_df


def plot_1_leader_swaps(metrics_df):
    """Figure 1: Leader Swap Timeline"""
    print("\n   🎨 Figure 1: Leader Swaps...")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Find leader at each qubit count (highest efficiency)
    leaders = []
    for n in sorted(metrics_df['qubits_orig'].unique()):
        n_data = metrics_df[metrics_df['qubits_orig'] == n]
        if not n_data.empty and 'efficiency' in n_data.columns:
            leader = n_data.loc[n_data['efficiency'].idxmax(), 'technique']
            leaders.append({'qubits': n, 'leader': leader})
    
    if not leaders:
        print("   ⚠ No leader data available")
        return
    
    leader_df = pd.DataFrame(leaders)
    
    # Build regions
    current_leader = None
    start_n = None
    regions = []
    
    for i, row in leader_df.iterrows():
        if row['leader'] != current_leader:
            if current_leader is not None:
                regions.append({'start': start_n, 'end': row['qubits'], 'leader': current_leader})
            current_leader = row['leader']
            start_n = row['qubits']
    
    if current_leader is not None:
        regions.append({'start': start_n, 'end': leader_df['qubits'].max(), 'leader': current_leader})
    
    # Plot
    y_positions = {
        '1_post_partitioning': 0.3,
        '2_pre_partitioning': 0.5,
        '4_only_distribution': 0.7
    }
    
    for region in regions:
        ax.barh(y_positions[region['leader']], 
                region['end'] - region['start'],
                left=region['start'],
                height=0.15,
                color=COLORS[region['leader']],
                alpha=0.7,
                edgecolor='black',
                linewidth=1)
    
    # Mark crossovers
    crossovers = []
    for i in range(len(regions) - 1):
        if regions[i]['leader'] != regions[i+1]['leader']:
            crossover_n = regions[i]['end']
            crossovers.append(crossover_n)
            ax.axvline(crossover_n, color='black', linestyle='--', alpha=0.3)
            ax.plot(crossover_n, y_positions[regions[i]['leader']], 
                   'kx', markersize=8, markeredgewidth=2)
    
    ax.set_xlabel('Number of Qubits', fontsize=11, fontweight='bold')
    ax.set_ylabel('Leading Technique', fontsize=11, fontweight='bold')
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels([LABELS[k] for k in y_positions.keys()])
    ax.set_xlim(0, leader_df['qubits'].max() + 2)
    ax.set_ylim(0.1, 0.9)
    ax.grid(axis='x', alpha=0.3, linestyle=':')
    
    title = 'Optimal Technique Changes With Circuit Size'
    if crossovers:
        title += f'\nCrossovers at n = {", ".join(map(str, crossovers))}'
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('figure1_leader_swaps.pdf')
    print("   ✓ Saved: figure1_leader_swaps.pdf")


def plot_2_runtime_comparison(metrics_df):
    """Figure 2: Runtime Comparison (simpler than scaling when data is sparse)"""
    print("   🎨 Figure 2: Runtime Comparison...")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for tid in TECHS:
        tech_data = metrics_df[metrics_df['technique'] == tid].sort_values('qubits_orig')
        
        if len(tech_data) < 2:
            continue
        
        n = tech_data['qubits_orig'].values
        t = tech_data['time_sec'].values
        
        valid = (t > 0) & np.isfinite(t) & (n > 0)
        n, t = n[valid], t[valid]
        
        if len(n) < 2:
            continue
        
        # Plot with connecting lines
        ax.plot(n, t, 'o-', color=COLORS[tid], label=LABELS[tid],
               markersize=8, linewidth=2, alpha=0.7, markeredgecolor='black', markeredgewidth=0.5)
    
    ax.set_xlabel('Number of Qubits', fontsize=11, fontweight='bold')
    ax.set_ylabel('Runtime (seconds)', fontsize=11, fontweight='bold')
    ax.set_title('Runtime Comparison Across Techniques', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=9)
    
    plt.tight_layout()
    plt.savefig('figure2_runtime.pdf')
    print("   ✓ Saved: figure2_runtime.pdf")


def plot_3_quality_comparison(metrics_df):
    """Figure 3: Quality Comparison"""
    print("   🎨 Figure 3: Quality Comparison...")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for tid in TECHS:
        tech_data = metrics_df[metrics_df['technique'] == tid].sort_values('qubits_orig')
        
        if len(tech_data) < 2:
            continue
        
        n = tech_data['qubits_orig'].values
        q = tech_data['reconstructed_val'].values
        
        valid = np.isfinite(q) & (n > 0)
        n, q = n[valid], q[valid]
        
        if len(n) < 2:
            continue
        
        ax.plot(n, q, 'o-', color=COLORS[tid], label=LABELS[tid],
               markersize=8, linewidth=2, alpha=0.7, markeredgecolor='black', markeredgewidth=0.5)
    
    ax.set_xlabel('Number of Qubits', fontsize=11, fontweight='bold')
    ax.set_ylabel('Reconstructed Value', fontsize=11, fontweight='bold')
    ax.set_title('Output Quality Comparison', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=9)
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figure3_quality.pdf')
    print("   ✓ Saved: figure3_quality.pdf")


def plot_4_efficiency_heatmap(metrics_df):
    """Figure 4: Efficiency Heatmap"""
    print("   🎨 Figure 4: Efficiency Heatmap...")
    
    # Pivot data for heatmap
    pivot_data = metrics_df.pivot_table(
        values='efficiency',
        index='qubits_orig',
        columns='technique',
        aggfunc='mean'
    )
    
    if pivot_data.empty:
        print("   ⚠ No data for heatmap")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create heatmap
    im = ax.imshow(pivot_data.T, aspect='auto', cmap='RdYlGn', interpolation='nearest')
    
    # Set ticks
    ax.set_xticks(range(len(pivot_data.index)))
    ax.set_xticklabels([int(x) for x in pivot_data.index], rotation=45)
    ax.set_yticks(range(len(pivot_data.columns)))
    ax.set_yticklabels([LABELS.get(c, c) for c in pivot_data.columns])
    
    ax.set_xlabel('Number of Qubits', fontsize=11, fontweight='bold')
    ax.set_ylabel('Technique', fontsize=11, fontweight='bold')
    ax.set_title('Efficiency Across Scales\n(darker green = better)', fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Efficiency', rotation=270, labelpad=20)
    
    # Annotate cells with values
    for i in range(len(pivot_data.columns)):
        for j in range(len(pivot_data.index)):
            val = pivot_data.iloc[j, i]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       color='white' if val < pivot_data.values[~np.isnan(pivot_data.values)].mean() else 'black',
                       fontsize=7)
    
    plt.tight_layout()
    plt.savefig('figure4_heatmap.pdf')
    print("   ✓ Saved: figure4_heatmap.pdf")


def generate_summary_table(metrics_df):
    """Generate summary table"""
    print("\n   📋 Summary Table...")
    
    summary = []
    for tid in TECHS:
        tech_data = metrics_df[metrics_df['technique'] == tid]
        if tech_data.empty:
            continue
        
        summary.append({
            'Technique': LABELS[tid],
            'Avg. Runtime (s)': f"{tech_data['time_sec'].mean():.2f} ± {tech_data['time_sec'].std():.2f}",
            'Avg. Reconst. Val': f"{tech_data['reconstructed_val'].mean():.3f} ± {tech_data['reconstructed_val'].std():.3f}",
            'Avg. Efficiency': f"{tech_data['efficiency'].mean():.4f}",
            'Qubit Range': f"{int(tech_data['qubits_orig'].min())}–{int(tech_data['qubits_orig'].max())}",
            'N': len(tech_data)
        })
    
    summary_df = pd.DataFrame(summary)
    
    with open('table1_summary.tex', 'w') as f:
        f.write(summary_df.to_latex(index=False, escape=False))
    summary_df.to_csv('table1_summary.csv', index=False)
    
    print("   ✓ Saved: table1_summary.tex and table1_summary.csv")
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)


def main():
    if len(sys.argv) < 2:
        print("\nUsage: python generate_plots_final.py <csv_file>")
        print("Example: python generate_plots_final.py cutting_results_all.csv\n")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("DISTRIBUTED QUANTUM CIRCUIT OPTIMIZATION - FIGURE GENERATOR")
    print("="*80)
    
    # Load
    print("\n📊 Loading data...")
    try:
        df = load_and_prepare_data(sys.argv[1])
    except Exception as e:
        print(f"\n❌ ERROR: {e}\n")
        sys.exit(1)
    
    # Check baseline
    baseline = df[df["test_id"] == "3_only_preopt"]
    if not baseline.empty:
        has_exact = baseline["exact_val"].notna().any()
        has_reconst = baseline["reconstructed_val"].notna().any()
        print(f"\n   ℹ️  Baseline found: exact_val={has_exact}, reconstructed_val={has_reconst}")
        if not has_exact and not has_reconst:
            print("   ⚠️  Baseline has no values - using alternative comparison method")
    else:
        print("   ⚠️  No baseline found - comparing techniques directly")
    
    # Compute metrics
    print("\n⚙️  Computing metrics...")
    try:
        metrics_df = compute_metrics_no_baseline(df)
        print(f"\n   ✓ Ready: {len(metrics_df)} data points")
    except Exception as e:
        print(f"\n❌ ERROR: {e}\n")
        sys.exit(1)
    
    # Generate plots
    print("\n🎨 Generating figures...")
    
    try:
        plot_1_leader_swaps(metrics_df)
    except Exception as e:
        print(f"   ⚠️  Figure 1 failed: {e}")
    
    try:
        plot_2_runtime_comparison(metrics_df)
    except Exception as e:
        print(f"   ⚠️  Figure 2 failed: {e}")
    
    try:
        plot_3_quality_comparison(metrics_df)
    except Exception as e:
        print(f"   ⚠️  Figure 3 failed: {e}")
    
    try:
        plot_4_efficiency_heatmap(metrics_df)
    except Exception as e:
        print(f"   ⚠️  Figure 4 failed: {e}")
    
    # Table
    try:
        generate_summary_table(metrics_df)
    except Exception as e:
        print(f"\n   ⚠️  Table failed: {e}")
    
    print("\n" + "="*80)
    print("✅ DONE! Check current directory for:")
    print("="*80)
    print("  - figure1_leader_swaps.pdf")
    print("  - figure2_runtime.pdf")
    print("  - figure3_quality.pdf")
    print("  - figure4_heatmap.pdf")
    print("  - table1_summary.tex/.csv")
    print("\n🚀 Ready for your paper!\n")


if __name__ == "__main__":
    main()