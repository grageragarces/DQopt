"""
Plotting functions for quantum circuit cutting results analysis.
Compares 4 techniques: Post partitioning, Pre partitioning, Only pre-optimisation, Only distribution
Modified to calculate error rates relative to baseline (Only Pre-optimisation)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (20, 12)
plt.rcParams['font.size'] = 10

# Define color scheme for techniques
COLORS = {
    '1_post_partitioning': '#2E86AB',  # Blue
    '2_pre_partitioning': '#A23B72',   # Purple
    '3_only_preopt': '#F18F01',        # Orange (baseline)
    '4_only_distribution': '#C73E1D'   # Red
}

LABELS = {
    '1_post_partitioning': 'Post Partitioning',
    '2_pre_partitioning': 'Pre Partitioning',
    '3_only_preopt': 'Only Pre-optimisation (Baseline)',
    '4_only_distribution': 'Only Distribution'
}

def load_and_prepare_data(filepath: str) -> pd.DataFrame:
    """
    Load and prepare the cutting results data.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        Prepared DataFrame
    """
    df = pd.read_csv(filepath)
    
    # Extract algorithm name and number of qubits from qasm_file
    df['algorithm'] = df['qasm_file'].str.extract(r'^([a-z\-]+)_')[0]
    df['n_qubits'] = df['qasm_file'].str.extract(r'_(\d+)\.qasm$')[0].astype(float)
    
    # Create a clean technique name
    df['technique'] = df['test_id']
    
    # Calculate error rate relative to baseline (Only Pre-optimisation)
    # For each qasm_file, get the exact_val from the baseline (3_only_preopt)
    baseline_df = df[df['technique'] == '3_only_preopt'][['qasm_file', 'exact_val']].copy()
    baseline_df.rename(columns={'exact_val': 'baseline_val'}, inplace=True)
    
    # Merge baseline values back to main dataframe
    df = df.merge(baseline_df, on='qasm_file', how='left')
    
    # Calculate error rate as |reconstructed_val - baseline_val|
    # For the baseline technique itself, error_rate will be 0
    df['error_rate'] = np.abs(df['reconstructed_val'] - df['baseline_val'])
    
    # For baseline technique, set error_rate to 0 explicitly
    df.loc[df['technique'] == '3_only_preopt', 'error_rate'] = 0.0
    
    return df

def remove_outliers(df: pd.DataFrame, column: str, method: str = 'iqr') -> pd.DataFrame:
    """
    Remove outliers from the data using IQR method.
    
    Args:
        df: DataFrame
        column: Column to check for outliers
        method: 'iqr' or 'zscore'
        
    Returns:
        DataFrame with outliers removed
    """
    df_clean = df.copy()
    
    for technique in df['technique'].unique():
        mask = df_clean['technique'] == technique
        data = df_clean.loc[mask, column].dropna()
        
        if len(data) == 0:
            continue
            
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outlier_mask = (df_clean[column] < lower_bound) | (df_clean[column] > upper_bound)
        else:  # zscore
            z_scores = np.abs(stats.zscore(data))
            outlier_mask = z_scores > 3
            
        df_clean.loc[mask & outlier_mask, column] = np.nan
    
    return df_clean

def remove_outliers_per_algorithm(df: pd.DataFrame, column: str, method: str = 'iqr') -> pd.DataFrame:
    """
    Remove outliers from the data per algorithm-technique combination.
    This treats each algorithm equally, preventing large-valued algorithms from dominating.
    
    Args:
        df: DataFrame
        column: Column to check for outliers
        method: 'iqr' or 'zscore'
        
    Returns:
        DataFrame with outliers removed
    """
    df_clean = df.copy()
    
    # Remove outliers per algorithm-technique combination
    for algorithm in df['algorithm'].unique():
        for technique in df['technique'].unique():
            mask = (df_clean['algorithm'] == algorithm) & (df_clean['technique'] == technique)
            data = df_clean.loc[mask, column].dropna()
            
            if len(data) == 0:
                continue
                
            if method == 'iqr':
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_mask = (df_clean[column] < lower_bound) | (df_clean[column] > upper_bound)
            else:  # zscore
                z_scores = np.abs(stats.zscore(data))
                outlier_mask = z_scores > 3
                
            df_clean.loc[mask & outlier_mask, column] = np.nan
    
    return df_clean

def calculate_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate efficiency metric E for leader swaps.
    Efficiency could be defined as: E = 1 / (leader_swaps + 1) or similar metric
    
    For now, we'll use available metrics. If leader swap data is available, adjust accordingly.
    """
    # This is a placeholder - adjust based on actual leader swap data in your dataset
    # For now, we'll create a proxy efficiency metric based on width differences
    df['efficiency'] = 1.0 / (df['width_orig'] - df['width_sub_A'].fillna(0) + 1)
    return df

def plot_error_rate_vs_qubits(df: pd.DataFrame, algorithm: str = None, remove_outliers_flag: bool = False, ax=None , title_subplot = False):
    """
    Plot error rate vs number of qubits for each technique.
    Error rate is now calculated as |reconstructed_val - baseline_val|
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers
        ax: Matplotlib axis object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter data
    plot_df = df.copy()
    if algorithm:
        plot_df = plot_df[plot_df['algorithm'] == algorithm]
    
    if remove_outliers_flag:
        plot_df = remove_outliers(plot_df, 'error_rate')
    
    # Plot for each technique (including baseline with error_rate = 0)
    for technique in sorted(plot_df['technique'].unique()):
        tech_data = plot_df[plot_df['technique'] == technique].dropna(subset=['error_rate', 'n_qubits'])
        
        if len(tech_data) == 0:
            continue
        
        # Group by n_qubits and calculate mean and std
        grouped = tech_data.groupby('n_qubits')['error_rate'].agg(['mean', 'std', 'count']).reset_index()
        
        ax.errorbar(grouped['n_qubits'], grouped['mean'], 
                   yerr=grouped['std'] / np.sqrt(grouped['count']),
                   marker='o', label=LABELS[technique], 
                   color=COLORS[technique], linewidth=2, markersize=8, capsize=5, alpha=0.7)
    
    ax.set_xlabel('Number of Qubits', fontsize=12, fontweight='bold')
    ax.set_ylabel('Error Rate (vs Baseline)', fontsize=12, fontweight='bold')
    title = f'Error Rate vs Number of Qubits (Relative to Baseline)'
    if algorithm:
        title += f' - {algorithm.upper()}'
    if remove_outliers_flag:
        title += ' (Outliers Removed)'
    if title_subplot:
        title_suplot = f'{algorithm.upper()}'
        ax.set_title(title_suplot, fontsize=14, fontweight='bold')
    else:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    return ax

def plot_error_rate_vs_qubits_per_algorithm(df: pd.DataFrame, algorithm: str = None, 
                                            remove_outliers_flag: bool = False, ax=None):
    """
    Plot error rate vs number of qubits for each technique.
    Uses per-algorithm outlier removal to treat each algorithm equally.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers per algorithm
        ax: Matplotlib axis object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter data
    plot_df = df.copy()
    if algorithm:
        plot_df = plot_df[plot_df['algorithm'] == algorithm]
    
    if remove_outliers_flag:
        plot_df = remove_outliers_per_algorithm(plot_df, 'error_rate')
    
    # Plot for each technique (including baseline with error_rate = 0)
    for technique in sorted(plot_df['technique'].unique()):
        tech_data = plot_df[plot_df['technique'] == technique].dropna(subset=['error_rate', 'n_qubits'])
        
        if len(tech_data) == 0:
            continue
        
        # Group by n_qubits and calculate mean and std
        grouped = tech_data.groupby('n_qubits')['error_rate'].agg(['mean', 'std', 'count']).reset_index()
        
        ax.errorbar(grouped['n_qubits'], grouped['mean'], 
                   yerr=grouped['std'] / np.sqrt(grouped['count']),
                   marker='o', label=LABELS[technique], 
                   color=COLORS[technique], linewidth=2, markersize=8, capsize=5, alpha=0.7)
    
    ax.set_xlabel('Number of Qubits', fontsize=12, fontweight='bold')
    ax.set_ylabel('Error Rate (vs Baseline)', fontsize=12, fontweight='bold')
    title = f'Error Rate vs Number of Qubits (Relative to Baseline)'
    if algorithm:
        title += f' - {algorithm.upper()}'
    if remove_outliers_flag:
        title += ' (Per-Algorithm Outliers Removed)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    return ax

def plot_runtime_vs_qubits(df: pd.DataFrame, algorithm: str = None, remove_outliers_flag: bool = False, ax=None, title_subplot = False):
    """
    Plot runtime vs number of qubits for each technique.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers
        ax: Matplotlib axis object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter data
    plot_df = df.copy()
    if algorithm:
        plot_df = plot_df[plot_df['algorithm'] == algorithm]
    
    if remove_outliers_flag:
        plot_df = remove_outliers(plot_df, 'time_sec')
    
    # Plot for each technique
    for technique in sorted(plot_df['technique'].unique()):
        if technique == '3_only_preopt':
            continue  # Skip baseline if no runtime data
            
        tech_data = plot_df[plot_df['technique'] == technique].dropna(subset=['time_sec', 'n_qubits'])
        
        if len(tech_data) == 0:
            continue
        
        # Group by n_qubits and calculate mean and std
        grouped = tech_data.groupby('n_qubits')['time_sec'].agg(['mean', 'std', 'count']).reset_index()
        
        ax.errorbar(grouped['n_qubits'], grouped['mean'], 
                   yerr=grouped['std'] / np.sqrt(grouped['count']),
                   marker='s', label=LABELS[technique], 
                   color=COLORS[technique], linewidth=2, markersize=8, capsize=5, alpha=0.7)
    
    ax.set_xlabel('Number of Qubits', fontsize=12, fontweight='bold')
    ax.set_ylabel('Runtime (seconds)', fontsize=12, fontweight='bold')
    title = f'Runtime vs Number of Qubits'
    if algorithm:
        title += f' - {algorithm.upper()}'
    if remove_outliers_flag:
        title += ' (Outliers Removed)'
    if title_subplot:
        title_suplot = f'{algorithm.upper()}'
        ax.set_title(title_suplot, fontsize=14, fontweight='bold')
    else:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    return ax

def plot_runtime_vs_qubits_per_algorithm(df: pd.DataFrame, algorithm: str = None, 
                                         remove_outliers_flag: bool = False, ax=None):
    """
    Plot runtime vs number of qubits for each technique.
    Uses per-algorithm outlier removal to treat each algorithm equally.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers per algorithm
        ax: Matplotlib axis object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter data
    plot_df = df.copy()
    if algorithm:
        plot_df = plot_df[plot_df['algorithm'] == algorithm]
    
    if remove_outliers_flag:
        plot_df = remove_outliers_per_algorithm(plot_df, 'time_sec')
    
    # Plot for each technique
    for technique in sorted(plot_df['technique'].unique()):
        if technique == '3_only_preopt':
            continue  # Skip baseline if no runtime data
            
        tech_data = plot_df[plot_df['technique'] == technique].dropna(subset=['time_sec', 'n_qubits'])
        
        if len(tech_data) == 0:
            continue
        
        # Group by n_qubits and calculate mean and std
        grouped = tech_data.groupby('n_qubits')['time_sec'].agg(['mean', 'std', 'count']).reset_index()
        
        ax.errorbar(grouped['n_qubits'], grouped['mean'], 
                   yerr=grouped['std'] / np.sqrt(grouped['count']),
                   marker='s', label=LABELS[technique], 
                   color=COLORS[technique], linewidth=2, markersize=8, capsize=5, alpha=0.7)
    
    ax.set_xlabel('Number of Qubits', fontsize=12, fontweight='bold')
    ax.set_ylabel('Runtime (seconds)', fontsize=12, fontweight='bold')
    title = f'Runtime vs Number of Qubits'
    if algorithm:
        title += f' - {algorithm.upper()}'
    if remove_outliers_flag:
        title += ' (Per-Algorithm Outliers Removed)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    return ax

def create_efficiency_table(df: pd.DataFrame, algorithm: str = None, remove_outliers_flag: bool = False, ax=None):
    """
    Create a table showing efficiency metrics for each technique.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers
        ax: Matplotlib axis object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    
    # Filter data
    plot_df = df.copy()
    if algorithm:
        plot_df = plot_df[plot_df['algorithm'] == algorithm]
    
    # Calculate efficiency metric
    plot_df = calculate_efficiency(plot_df)
    
    if remove_outliers_flag:
        plot_df = remove_outliers(plot_df, 'efficiency')
    
    # Create summary statistics
    summary_data = []
    for technique in sorted(plot_df['technique'].unique()):
        tech_data = plot_df[plot_df['technique'] == technique].dropna(subset=['efficiency'])
        
        if len(tech_data) == 0:
            continue
        
        summary_data.append({
            'Technique': LABELS[technique],
            'Mean Efficiency': f"{tech_data['efficiency'].mean():.4f}",
            'Std Dev': f"{tech_data['efficiency'].std():.4f}",
            'Min': f"{tech_data['efficiency'].min():.4f}",
            'Max': f"{tech_data['efficiency'].max():.4f}",
            'Count': len(tech_data)
        })
    
    # Create table
    ax.axis('tight')
    ax.axis('off')
    
    if summary_data:
        table_df = pd.DataFrame(summary_data)
        table = ax.table(cellText=table_df.values, colLabels=table_df.columns,
                        cellLoc='center', loc='center', colWidths=[0.3, 0.15, 0.15, 0.1, 0.1, 0.1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(len(table_df.columns)):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(summary_data) + 1):
            for j in range(len(table_df.columns)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#E7E6E6')
    
    title = 'Efficiency Metrics by Technique'
    if algorithm:
        title += f' - {algorithm.upper()}'
    if remove_outliers_flag:
        title += ' (Outliers Removed)'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    return ax

def create_efficiency_table_per_algorithm(df: pd.DataFrame, algorithm: str = None, 
                                          remove_outliers_flag: bool = False, ax=None):
    """
    Create a table showing efficiency metrics for each technique.
    Uses per-algorithm outlier removal to treat each algorithm equally.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers per algorithm
        ax: Matplotlib axis object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    
    # Filter data
    plot_df = df.copy()
    if algorithm:
        plot_df = plot_df[plot_df['algorithm'] == algorithm]
    
    # Calculate efficiency metric
    plot_df = calculate_efficiency(plot_df)
    
    if remove_outliers_flag:
        plot_df = remove_outliers_per_algorithm(plot_df, 'efficiency')
    
    # Create summary statistics
    summary_data = []
    for technique in sorted(plot_df['technique'].unique()):
        tech_data = plot_df[plot_df['technique'] == technique].dropna(subset=['efficiency'])
        
        if len(tech_data) == 0:
            continue
        
        summary_data.append({
            'Technique': LABELS[technique],
            'Mean Efficiency': f"{tech_data['efficiency'].mean():.4f}",
            'Std Dev': f"{tech_data['efficiency'].std():.4f}",
            'Min': f"{tech_data['efficiency'].min():.4f}",
            'Max': f"{tech_data['efficiency'].max():.4f}",
            'Count': len(tech_data)
        })
    
    # Create table
    ax.axis('tight')
    ax.axis('off')
    
    if summary_data:
        table_df = pd.DataFrame(summary_data)
        table = ax.table(cellText=table_df.values, colLabels=table_df.columns,
                        cellLoc='center', loc='center', colWidths=[0.3, 0.15, 0.15, 0.1, 0.1, 0.1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(len(table_df.columns)):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(summary_data) + 1):
            for j in range(len(table_df.columns)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#E7E6E6')
    
    title = 'Efficiency Metrics by Technique'
    if algorithm:
        title += f' - {algorithm.upper()}'
    if remove_outliers_flag:
        title += ' (Per-Algorithm Outliers Removed)'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    return ax

def plot_all_metrics_combined(df: pd.DataFrame, algorithm: str = None, remove_outliers_flag: bool = False):
    """
    Create a combined figure with all three metrics.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers
        
    Returns:
        Figure object
    """
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3, height_ratios=[1, 1, 0.6])
    
    # Error rate plot
    ax1 = fig.add_subplot(gs[0, :])
    plot_error_rate_vs_qubits(df, algorithm, remove_outliers_flag, ax1)
    
    # Runtime plot
    ax2 = fig.add_subplot(gs[1, :])
    plot_runtime_vs_qubits(df, algorithm, remove_outliers_flag, ax2)
    
    # # Efficiency table
    # ax3 = fig.add_subplot(gs[2, :])
    # create_efficiency_table(df, algorithm, remove_outliers_flag, ax3)
    
    # Overall title
    title = 'Quantum Circuit Cutting Technique Comparison (Error vs Baseline)'
    if algorithm:
        title += f' - {algorithm.upper()} Algorithm'
    if remove_outliers_flag:
        title += ' (Outliers Removed)'
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    return fig

def plot_all_metrics_combined_per_algorithm(df: pd.DataFrame, algorithm: str = None, 
                                            remove_outliers_flag: bool = False):
    """
    Create a combined figure with all three metrics.
    Uses per-algorithm outlier removal to treat each algorithm equally.
    
    Args:
        df: DataFrame with results
        algorithm: Specific algorithm to plot (None for all)
        remove_outliers_flag: Whether to remove outliers (per algorithm-technique combination)
        
    Returns:
        Figure object
    """
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3, height_ratios=[1, 1, 0.6])
    
    # Error rate plot
    ax1 = fig.add_subplot(gs[0, :])
    plot_error_rate_vs_qubits_per_algorithm(df, algorithm, remove_outliers_flag, ax1)
    
    # Runtime plot
    ax2 = fig.add_subplot(gs[1, :])
    plot_runtime_vs_qubits_per_algorithm(df, algorithm, remove_outliers_flag, ax2)
    
    # # Efficiency table
    # ax3 = fig.add_subplot(gs[2, :])
    # create_efficiency_table_per_algorithm(df, algorithm, remove_outliers_flag, ax3)
    
    # Overall title
    title = 'Quantum Circuit Cutting Technique Comparison (Error vs Baseline, Per-Algorithm Outlier Removal)'
    if algorithm:
        title += f' - {algorithm.upper()} Algorithm'
    if remove_outliers_flag:
        title += ' (Outliers Removed Per Algorithm)'
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    return fig

def create_comparison_summary(df: pd.DataFrame):
    """
    Create a summary comparison of all techniques across all algorithms.
    
    Args:
        df: DataFrame with results
        
    Returns:
        DataFrame with summary statistics
    """
    summary_list = []
    
    for algorithm in sorted(df['algorithm'].unique()):
        algo_df = df[df['algorithm'] == algorithm]
        
        for technique in sorted(df['technique'].unique()):
            tech_df = algo_df[algo_df['technique'] == technique]
            
            if len(tech_df) == 0:
                continue
            
            summary_list.append({
                'Algorithm': algorithm,
                'Technique': LABELS[technique],
                'Avg Error Rate (vs Baseline)': tech_df['error_rate'].mean(),
                'Avg Runtime (s)': tech_df['time_sec'].mean(),
                'Avg Qubits': tech_df['n_qubits'].mean(),
                'N Samples': len(tech_df)
            })
    
    return pd.DataFrame(summary_list)

def plot_technique_comparison_heatmap(df: pd.DataFrame, metric: str = 'error_rate'):
    """
    Create a heatmap comparing techniques across algorithms.
    Excludes the baseline technique and formats values to 3 decimal places.
    
    Args:
        df: DataFrame with results
        metric: Metric to compare ('error_rate' or 'time_sec')
        
    Returns:
        Figure object
    """
    # Exclude baseline technique
    df_filtered = df[df['technique'] != '3_only_preopt'].copy()
    
    # Prepare data for heatmap
    pivot_data = df_filtered.groupby(['algorithm', 'technique'])[metric].mean().reset_index()
    pivot_table = pivot_data.pivot(index='algorithm', columns='technique', values=metric)
    
    # Rename columns
    pivot_table.columns = [LABELS[col] for col in pivot_table.columns]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    metric_label = 'Error Rate (vs Baseline)' if metric == 'error_rate' else metric.replace('_', ' ').title()
    
    # Format annotation with proper decimal places - use scientific notation for very large/small numbers
    def format_annotation(val):
        if pd.isna(val):
            return ''
        elif abs(val) >= 1000 or (abs(val) < 0.001 and val != 0):
            return f'{val:.3e}'  # Scientific notation for very large or very small numbers
        else:
            return f'{val:.3f}'  # Regular format for normal range
    
    # Create custom annotations
    annotations = pivot_table.applymap(format_annotation)
    
    sns.heatmap(pivot_table, annot=annotations, fmt='', cmap='YlOrRd', ax=ax, 
                cbar_kws={'label': metric_label})
    
    ax.set_title(f'{metric_label} Comparison Across Algorithms and Techniques (Excluding Baseline)', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Technique', fontsize=12, fontweight='bold')
    ax.set_ylabel('Algorithm', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_technique_comparison_heatmap_excluding(df: pd.DataFrame, metric: str = 'error_rate', 
                                                exclude_algorithms: List[str] = None):
    """
    Create a heatmap comparing techniques across algorithms, with option to exclude specific algorithms.
    Excludes the baseline technique and formats values to 3 decimal places.
    
    Args:
        df: DataFrame with results
        metric: Metric to compare ('error_rate' or 'time_sec')
        exclude_algorithms: List of algorithm names to exclude (e.g., ['adder', 'qft'])
        
    Returns:
        Figure object
    """
    # Exclude baseline technique
    df_filtered = df[df['technique'] != '3_only_preopt'].copy()
    
    # Exclude specified algorithms
    if exclude_algorithms:
        df_filtered = df_filtered[~df_filtered['algorithm'].isin(exclude_algorithms)].copy()
    
    # Prepare data for heatmap
    pivot_data = df_filtered.groupby(['algorithm', 'technique'])[metric].mean().reset_index()
    pivot_table = pivot_data.pivot(index='algorithm', columns='technique', values=metric)
    
    # Rename columns
    pivot_table.columns = [LABELS[col] for col in pivot_table.columns]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    metric_label = 'Error Rate (vs Baseline)' if metric == 'error_rate' else metric.replace('_', ' ').title()
    
    # Format annotation with proper decimal places - use scientific notation for very large/small numbers
    def format_annotation(val):
        if pd.isna(val):
            return ''
        elif abs(val) >= 1000 or (abs(val) < 0.001 and val != 0):
            return f'{val:.3e}'  # Scientific notation for very large or very small numbers
        else:
            return f'{val:.3f}'  # Regular format for normal range
    
    # Create custom annotations
    annotations = pivot_table.applymap(format_annotation)
    
    sns.heatmap(pivot_table, annot=annotations, fmt='', cmap='YlOrRd', ax=ax, 
                cbar_kws={'label': metric_label})
    
    title = f'{metric_label} Comparison Across Algorithms and Techniques (Excluding Baseline'
    if exclude_algorithms:
        title += f' & {", ".join(exclude_algorithms)}'
    title += ')'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Technique', fontsize=12, fontweight='bold')
    ax.set_ylabel('Algorithm', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    return fig

def generate_all_plots(filepath: str, output_dir: str = './plots'):
    """
    Generate all plots and save them.
    
    Args:
        filepath: Path to the CSV file
        output_dir: Directory to save plots
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    df = load_and_prepare_data(filepath)
    
    # Get list of algorithms
    algorithms = sorted(df['algorithm'].unique())
    
    # 1. All algorithms combined - with outliers
    fig = plot_all_metrics_combined(df, algorithm=None, remove_outliers_flag=False)
    fig.savefig(f'{output_dir}/all_algorithms_with_outliers.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. All algorithms combined - without outliers
    fig = plot_all_metrics_combined(df, algorithm=None, remove_outliers_flag=True)
    fig.savefig(f'{output_dir}/all_algorithms_no_outliers.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Individual algorithm plots
    for algo in algorithms:
        # With outliers
        fig = plot_all_metrics_combined(df, algorithm=algo, remove_outliers_flag=False)
        fig.savefig(f'{output_dir}/{algo}_with_outliers.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Without outliers
        fig = plot_all_metrics_combined(df, algorithm=algo, remove_outliers_flag=True)
        fig.savefig(f'{output_dir}/{algo}_no_outliers.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Comparison heatmaps
    fig = plot_technique_comparison_heatmap(df, metric='error_rate')
    fig.savefig(f'{output_dir}/heatmap_error_rate.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    fig = plot_technique_comparison_heatmap(df, metric='time_sec')
    fig.savefig(f'{output_dir}/heatmap_runtime.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Summary statistics
    summary_df = create_comparison_summary(df)
    summary_df.to_csv(f'{output_dir}/summary_statistics.csv', index=False)
    
    print(f"All plots saved to {output_dir}/")
    print(f"Generated plots for {len(algorithms)} algorithms")
    
    return df, summary_df

if __name__ == "__main__":
    # Example usage
    df, summary = generate_all_plots('/mnt/user-data/uploads/cutting_results_all.csv')
    print("\nSummary Statistics:")
    print(summary)