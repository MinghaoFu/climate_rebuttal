#!/usr/bin/env python3
"""
Script to read CESM2 dataset and print shape information
"""

import numpy as np
import os

def read_cesm2_data():
    """
    Read CESM2 dataset and print shape information
    """
    # Path to the CESM2 data file
    data_file = "CESM2_pacific_grouped_SST.npy"
    
    if not os.path.exists(data_file):
        print(f"Error: File {data_file} not found!")
        return None
    
    print("=" * 50)
    print("CESM2 DATASET ANALYSIS")
    print("=" * 50)
    
    # Load the data
    print(f"Loading data from: {data_file}")
    data = np.load(data_file)
    
    # Print basic information
    print(f"\nDataset Shape: {data.shape}")
    print(f"Data Type: {data.dtype}")
    print(f"Number of Dimensions: {data.ndim}")
    
    # Print dimension information
    if data.ndim == 1:
        print(f"Total Elements: {data.size}")
    elif data.ndim == 2:
        print(f"Rows: {data.shape[0]}")
        print(f"Columns: {data.shape[1]}")
        print(f"Total Elements: {data.size}")
    elif data.ndim == 3:
        print(f"Dimension 1: {data.shape[0]}")
        print(f"Dimension 2: {data.shape[1]}")
        print(f"Dimension 3: {data.shape[2]}")
        print(f"Total Elements: {data.size}")
    elif data.ndim == 4:
        print(f"Dimension 1: {data.shape[0]}")
        print(f"Dimension 2: {data.shape[1]}")
        print(f"Dimension 3: {data.shape[2]}")
        print(f"Dimension 4: {data.shape[3]}")
        print(f"Total Elements: {data.size}")
    
    # Print basic statistics
    print(f"\nData Statistics:")
    print(f"  Minimum: {np.min(data):.6f}")
    print(f"  Maximum: {np.max(data):.6f}")
    print(f"  Mean: {np.mean(data):.6f}")
    print(f"  Standard Deviation: {np.std(data):.6f}")
    
    # Check for NaN values
    nan_count = np.isnan(data).sum()
    if nan_count > 0:
        print(f"  NaN values: {nan_count}")
    else:
        print(f"  NaN values: None")
    
    # Check for infinite values
    inf_count = np.isinf(data).sum()
    if inf_count > 0:
        print(f"  Infinite values: {inf_count}")
    else:
        print(f"  Infinite values: None")
    
    # Memory usage
    memory_mb = data.nbytes / (1024 * 1024)
    print(f"\nMemory Usage: {memory_mb:.2f} MB")
    
    return data

def analyze_cesm2_structure(data):
    """
    Analyze the structure of CESM2 data to understand dimensions
    """
    print("\n" + "=" * 50)
    print("CESM2 DATA STRUCTURE ANALYSIS")
    print("=" * 50)
    
    if data is None:
        return
    
    # Based on the filename "CESM2_pacific_grouped_SST.npy", 
    # this is likely Sea Surface Temperature data for the Pacific region
    print("Dataset: CESM2 Pacific Grouped Sea Surface Temperature (SST)")
    
    if data.ndim == 2:
        print("Likely structure: (time_steps, spatial_points)")
        print(f"  - Time steps: {data.shape[0]}")
        print(f"  - Spatial points: {data.shape[1]}")
        
    elif data.ndim == 3:
        print("Likely structure: (time_steps, lat, lon)")
        print(f"  - Time steps: {data.shape[0]}")
        print(f"  - Latitude points: {data.shape[1]}")
        print(f"  - Longitude points: {data.shape[2]}")
        
    elif data.ndim == 4:
        print("Likely structure: (time_steps, ensemble_members, lat, lon)")
        print(f"  - Time steps: {data.shape[0]}")
        print(f"  - Ensemble members: {data.shape[1]}")
        print(f"  - Latitude points: {data.shape[2]}")
        print(f"  - Longitude points: {data.shape[3]}")
    
    # Show a small sample of the data
    print(f"\nData Sample (first 5 elements):")
    if data.size > 5:
        print(data.flatten()[:5])
    else:
        print(data.flatten())

def main():
    """
    Main function to read and analyze CESM2 data
    """
    # Read the data
    data = read_cesm2_data()
    
    # Analyze structure
    analyze_cesm2_structure(data)
    
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETED")
    print("=" * 50)

if __name__ == "__main__":
    main() 