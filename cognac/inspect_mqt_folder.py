#!/usr/bin/env python3
"""
Check what QASM files exist in your MQT folder and their actual qubit counts.
This will show you exactly what you ran over multiple script executions.
"""

import os
from pathlib import Path
from qiskit import QuantumCircuit

def check_mqt_folder(base_dir="./MQT"):
    """Check all QASM files in MQT folder and show qubit counts."""
    
    if not os.path.exists(base_dir):
        print(f"❌ MQT folder not found at: {base_dir}")
        print("Please run this script from the same directory where your MQT folder is located.")
        return
    
    print("="*80)
    print("CHECKING MQT FOLDER CONTENTS")
    print("="*80)
    
    # Find all .qasm files
    qasm_files = list(Path(base_dir).rglob("*.qasm"))
    
    if not qasm_files:
        print(f"No .qasm files found in {base_dir}")
        return
    
    print(f"\nFound {len(qasm_files)} QASM files\n")
    
    # Parse filenames to extract algorithm and index
    file_data = []
    for filepath in qasm_files:
        filename = filepath.name
        
        # Extract algorithm name and index from filename
        # Expected format: algorithm_indep_qiskit_INDEX.qasm
        parts = filename.replace('.qasm', '').split('_')
        
        # Try to find the index (last numeric part)
        index = None
        for part in reversed(parts):
            try:
                index = int(part)
                break
            except ValueError:
                continue
        
        # Get algorithm name (first part before _indep or _mapped)
        algo = parts[0] if parts else 'unknown'
        
        # Load and check qubit count
        try:
            qc = QuantumCircuit.from_qasm_file(str(filepath))
            n_qubits = qc.num_qubits
            file_data.append({
                'algorithm': algo,
                'index': index,
                'qubits': n_qubits,
                'filename': filename
            })
        except Exception as e:
            print(f"⚠️  Could not load {filename}: {e}")
    
    # Sort by algorithm and index
    file_data.sort(key=lambda x: (x['algorithm'], x['index'] if x['index'] else 0))
    
    # Group by algorithm
    algorithms = {}
    for item in file_data:
        algo = item['algorithm']
        if algo not in algorithms:
            algorithms[algo] = []
        algorithms[algo].append(item)
    
    # Display results
    print("\n" + "="*80)
    print("FILES GROUPED BY ALGORITHM")
    print("="*80)
    
    over_80_files = []
    
    for algo, files in sorted(algorithms.items()):
        print(f"\n{algo.upper()}:")
        print(f"  Found {len(files)} files")
        
        for item in files:
            marker = ""
            if item['qubits'] > 80:
                marker = " ⚠️  OVER 80 QUBITS!"
                over_80_files.append(item)
            
            print(f"    Index {item['index']:3d} → {item['qubits']:3d} qubits{marker}")
    
    # Summary of files > 80 qubits
    if over_80_files:
        print("\n" + "="*80)
        print(f"⚠️  FOUND {len(over_80_files)} FILES WITH > 80 QUBITS")
        print("="*80)
        for item in over_80_files:
            print(f"  {item['filename']}: {item['qubits']} qubits (index {item['index']})")
        
        print("\nThese files were included in your experiments!")
        print("This is why your cutting_results_all.csv has 85 and 100-qubit data.")
    else:
        print("\n✓ No files with > 80 qubits found")
    
    # Show what indices exist for each algorithm
    print("\n" + "="*80)
    print("INDICES AVAILABLE PER ALGORITHM")
    print("="*80)
    for algo, files in sorted(algorithms.items()):
        indices = sorted([f['index'] for f in files if f['index'] is not None])
        print(f"{algo}: {indices}")
    
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    print("Your `cutting_results_all.csv` contains data from these files.")
    print("You ran main.py multiple times with different `idxs` values,")
    print("and each run appended new results to the CSV.")
    print("\nIf you want to limit your paper to ≤ 80 qubits,")
    print("filter your CSV with: python filter_data_to_80_qubits.py")

if __name__ == "__main__":
    check_mqt_folder()
