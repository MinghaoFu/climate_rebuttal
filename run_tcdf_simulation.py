#!/usr/bin/env python3
"""
Script to run TCDF (Temporal Causal Discovery Framework) on simulated data.
Generates synthetic time series with known causal relationships and discovers them using TCDF.
"""

import numpy as np
import pandas as pd
import torch
import os
import sys
import matplotlib.pyplot as plt
import networkx as nx
from datetime import datetime

# Add TCDF to path
sys.path.append('TCDF')
import TCDF

def generate_simulated_data(n_times=1000, n_vars=5, noise_level=0.1, seed=42):
    """
    Generate simulated time series data with known causal relationships.
    
    Args:
        n_times: Number of time steps
        n_vars: Number of variables/dimensions
        noise_level: Standard deviation of noise
        seed: Random seed for reproducibility
    
    Returns:
        data: numpy array of shape (n_times, n_vars)
        true_causes: dictionary of true causal relationships
    """
    np.random.seed(seed)
    
    # Initialize data
    data = np.zeros((n_times, n_vars))
    
    # Add some random initial values
    data[0, :] = np.random.randn(n_vars)
    
    # Define causal relationships with delays
    # Format: (cause_idx, effect_idx, delay, strength)
    causal_relationships = [
        (0, 1, 2, 0.6),  # Variable 0 causes variable 1 with delay 2
        (1, 2, 1, 0.5),  # Variable 1 causes variable 2 with delay 1
        (2, 3, 3, 0.4),  # Variable 2 causes variable 3 with delay 3
        (0, 4, 1, 0.3),  # Variable 0 causes variable 4 with delay 1
    ]
    
    true_causes = {}
    
    # Generate time series with causal relationships
    for t in range(1, n_times):
        # Copy previous values
        data[t, :] = data[t-1, :] * 0.9  # Add some autoregressive component
        
        # Add causal effects
        for cause_idx, effect_idx, delay, strength in causal_relationships:
            if t >= delay:
                data[t, effect_idx] += strength * data[t-delay, cause_idx]
                # Store true causal relationship
                true_causes[(effect_idx, cause_idx)] = delay
        
        # Add noise
        data[t, :] += noise_level * np.random.randn(n_vars)
    
    return data, true_causes

def save_data_to_csv(data, filename='simulated_data.csv'):
    """Save the simulated data to a CSV file."""
    # Create column names
    column_names = [f'var_{i}' for i in range(data.shape[1])]
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=column_names)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Data saved to {filename}")
    return column_names

def run_tcdf_analysis(data_file, target_variables=None, **kwargs):
    """
    Run TCDF analysis on the data file.
    
    Args:
        data_file: Path to CSV data file
        target_variables: List of target variables to analyze (if None, analyze all)
        **kwargs: Additional TCDF parameters
    
    Returns:
        results: Dictionary containing TCDF results
    """
    # Default TCDF parameters
    default_params = {
        'cuda': torch.cuda.is_available(),
        'epochs': 1000,
        'kernel_size': 4,
        'layers': 1,
        'log_interval': 500,
        'lr': 0.01,
        'optimizername': 'Adam',
        'seed': 1111,
        'dilation_c': 4,
        'significance': 0.8
    }
    
    # Update with provided parameters
    default_params.update(kwargs)
    
    # Read data to get column names
    df_data = pd.read_csv(data_file)
    columns = list(df_data.columns)
    
    if target_variables is None:
        target_variables = columns
    
    print(f"Running TCDF analysis on {len(target_variables)} variables...")
    print(f"Parameters: {default_params}")
    
    all_causes = {}
    all_delays = {}
    all_losses = {}
    all_scores = {}
    
    # Run TCDF for each target variable
    for target in target_variables:
        print(f"\nAnalyzing target: {target}")
        
        causes, causes_with_delay, real_loss, scores = TCDF.findcauses(
            target, 
            file=data_file,
            **default_params
        )
        
        target_idx = columns.index(target)
        all_causes[target_idx] = causes
        all_delays.update(causes_with_delay)
        all_losses[target_idx] = real_loss
        all_scores[target_idx] = scores
    
    return {
        'causes': all_causes,
        'delays': all_delays,
        'losses': all_losses,
        'scores': all_scores,
        'columns': columns
    }

def evaluate_results(tcdf_results, true_causes, columns):
    """
    Evaluate TCDF results against true causal relationships.
    
    Args:
        tcdf_results: Results from TCDF analysis
        true_causes: Dictionary of true causal relationships
        columns: List of column names
    
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    discovered_causes = tcdf_results['delays']
    
    # Convert to sets for comparison
    true_pairs = set(true_causes.keys())
    discovered_pairs = set(discovered_causes.keys())
    
    # Calculate metrics
    tp = len(true_pairs.intersection(discovered_pairs))
    fp = len(discovered_pairs - true_pairs)
    fn = len(true_pairs - discovered_pairs)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Calculate delay accuracy
    delay_errors = []
    for pair in true_pairs.intersection(discovered_pairs):
        true_delay = true_causes[pair]
        discovered_delay = discovered_causes[pair]
        delay_errors.append(abs(true_delay - discovered_delay))
    
    avg_delay_error = np.mean(delay_errors) if delay_errors else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
        'avg_delay_error': avg_delay_error,
        'discovered_causes': discovered_causes,
        'true_causes': true_causes
    }

def plot_causal_graph(tcdf_results, true_causes, columns, save_path=None):
    """
    Plot the discovered causal graph and compare with true relationships.
    
    Args:
        tcdf_results: Results from TCDF analysis
        true_causes: Dictionary of true causal relationships
        columns: List of column names
        save_path: Path to save the plot (optional)
    """
    discovered_causes = tcdf_results['delays']
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot discovered causal graph
    G_discovered = nx.DiGraph()
    for c in columns:
        G_discovered.add_node(c)
    
    for pair in discovered_causes:
        p1, p2 = pair
        node_pair = (columns[p2], columns[p1])
        G_discovered.add_edge(node_pair[0], node_pair[1], weight=discovered_causes[pair])
    
    pos = nx.circular_layout(G_discovered)
    
    # Draw discovered graph
    ax1.set_title('Discovered Causal Relationships')
    nx.draw(G_discovered, pos, ax=ax1, with_labels=True, node_color='lightblue', 
            node_size=1000, font_size=10, font_weight='bold')
    
    # Add edge labels for discovered graph
    edge_labels_discovered = nx.get_edge_attributes(G_discovered, 'weight')
    nx.draw_networkx_edge_labels(G_discovered, pos, edge_labels=edge_labels_discovered, ax=ax1)
    
    # Plot true causal graph
    G_true = nx.DiGraph()
    for c in columns:
        G_true.add_node(c)
    
    for pair in true_causes:
        p1, p2 = pair
        node_pair = (columns[p2], columns[p1])
        G_true.add_edge(node_pair[0], node_pair[1], weight=true_causes[pair])
    
    # Draw true graph
    ax2.set_title('True Causal Relationships')
    nx.draw(G_true, pos, ax=ax2, with_labels=True, node_color='lightgreen', 
            node_size=1000, font_size=10, font_weight='bold')
    
    # Add edge labels for true graph
    edge_labels_true = nx.get_edge_attributes(G_true, 'weight')
    nx.draw_networkx_edge_labels(G_true, pos, edge_labels=edge_labels_true, ax=ax2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Graph saved to {save_path}")
    
    plt.show()

def main():
    """Main function to run the complete TCDF simulation."""
    print("=== TCDF Simulation Script ===")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Generate simulated data
    print("\n1. Generating simulated data...")
    n_times = 1000
    n_vars = 5
    data, true_causes = generate_simulated_data(n_times=n_times, n_vars=n_vars, seed=42)
    
    print(f"Generated data shape: {data.shape}")
    print(f"True causal relationships: {true_causes}")
    
    # Save data to CSV
    print("\n2. Saving data to CSV...")
    data_file = 'simulated_data.csv'
    columns = save_data_to_csv(data, data_file)
    
    # Run TCDF analysis
    print("\n3. Running TCDF analysis...")
    tcdf_results = run_tcdf_analysis(
        data_file,
        epochs=500,  # Reduced for faster execution
        log_interval=100
    )
    
    # Print discovered relationships
    print("\n4. Discovered causal relationships:")
    for pair in tcdf_results['delays']:
        p1, p2 = pair
        print(f"  {columns[p2]} causes {columns[p1]} with delay {tcdf_results['delays'][pair]}")
    
    # Evaluate results
    print("\n5. Evaluating results...")
    metrics = evaluate_results(tcdf_results, true_causes, columns)
    
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1 Score: {metrics['f1_score']:.3f}")
    print(f"Average delay error: {metrics['avg_delay_error']:.3f}")
    print(f"True positives: {metrics['true_positives']}")
    print(f"False positives: {metrics['false_positives']}")
    print(f"False negatives: {metrics['false_negatives']}")
    
    # Plot results
    print("\n6. Plotting causal graphs...")
    plot_causal_graph(tcdf_results, true_causes, columns, 'causal_graphs.png')
    
    print("\n=== Analysis Complete ===")

if __name__ == "__main__":
    main() 