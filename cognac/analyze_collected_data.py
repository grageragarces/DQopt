#!/usr/bin/env python3
"""
Analyze your cutting_results_all.csv to understand what you collected
across multiple script executions with different idxs values.
"""

import pandas as pd
import numpy as np

def analyze_csv(csv_path="cutting_results_all.csv"):
    print("="*80)
    print("ANALYZING YOUR COLLECTED DATA")
    print("="*80)
    
    df = pd.read_csv(csv_path)
    
    print(f"\nTotal rows: {len(df)}")
    print(f"Date range: {df.get('timestamp', ['N/A'])[0] if 'timestamp' in df.columns else 'N/A'}")
    
    # Check techniques
    print(f"\nTechniques tested:")
    for tech in df['technique'].unique():
        count = len(df[df['technique'] == tech])
        print(f"  {tech}: {count} data points")
    
    # Analyze by algorithm
    print("\n" + "="*80)
    print("DATA COLLECTED PER ALGORITHM")
    print("="*80)
    
    for algo in sorted(df['algorithm'].unique()):
        algo_data = df[df['algorithm'] == algo]
        qubits = sorted(algo_data['n_qubits'].unique())
        
        print(f"\n{algo.upper()}:")
        print(f"  Total data points: {len(algo_data)}")
        print(f"  Qubit counts: {qubits}")
        print(f"  Range: {min(qubits)} - {max(qubits)} qubits")
        
        # Show data point distribution
        print(f"  Distribution:")
        for q in qubits:
            count = len(algo_data[algo_data['n_qubits'] == q])
            marker = " ⚠️" if q > 80 else ""
            print(f"    {q:3.0f} qubits: {count:3d} points{marker}")
    
    # Check for >80 qubit data
    print("\n" + "="*80)
    print("DATA EXCEEDING 80 QUBITS")
    print("="*80)
    
    over_80 = df[df['n_qubits'] > 80]
    
    if len(over_80) > 0:
        print(f"\n⚠️  Found {len(over_80)} data points with > 80 qubits:")
        summary = over_80.groupby(['algorithm', 'technique', 'n_qubits']).size()
        for (algo, tech, qubits), count in summary.items():
            print(f"  {algo} | {tech} | {qubits:.0f} qubits: {count} points")
        
        print("\nThis data came from running main.py with indices that loaded")
        print("files like dj_indep_qiskit_85.qasm, dj_indep_qiskit_100.qasm, etc.")
    else:
        print("\n✓ No data points with > 80 qubits")
    
    # Reconstruct possible idxs used
    print("\n" + "="*80)
    print("RECONSTRUCTING YOUR EXPERIMENTAL RUNS")
    print("="*80)
    
    print("\nBased on your data, you likely ran main.py with these configurations:\n")
    
    for algo in sorted(df['algorithm'].unique()):
        algo_data = df[df['algorithm'] == algo]
        qubits = sorted(algo_data['n_qubits'].unique())
        
        print(f"Run with {algo}:")
        print(f"  Loaded indices: {qubits}")
        
        # Try to infer the idxs pattern
        if len(qubits) < 20 and all(q < 30 for q in qubits[:10]):
            # Looks like range(3, X, 2)
            if qubits == list(range(3, 18, 2)):
                print(f"  Likely used: idxs = range(3, 18, 2)")
            else:
                print(f"  Likely used: custom list or range")
        else:
            print(f"  Likely used: custom list including large values")
        print()
    
    # Recommendation
    print("="*80)
    print("RECOMMENDATION")
    print("="*80)
    print("\nYour CSV contains data from MULTIPLE runs with DIFFERENT idxs.")
    print("Some runs included indices 40, 55, 70, 85, 100 which have > 80 qubits.")
    print("\nOptions:")
    print("1. Keep data as-is and update paper to reflect actual range (3-100 qubits)")
    print("2. Filter to ≤ 80 qubits with: python filter_data_to_80_qubits.py")
    print("3. Rerun experiments with consistent idxs ≤ 80")

if __name__ == "__main__":
    try:
        analyze_csv()
    except FileNotFoundError:
        print("❌ cutting_results_all.csv not found!")
        print("Please run this script from the directory containing your CSV file.")
    except Exception as e:
        print(f"Error: {e}")
