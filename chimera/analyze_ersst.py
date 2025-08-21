#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def analyze_ersst_data():
    """Comprehensive analysis of ERSST data"""
    
    print("Loading ERSST data...")
    data = np.load('/home/minghao/workspace/climate_rebuttal/ersst_combined.npy')
    
    print(f"Original data shape: {data.shape}")
    print(f"Data type: {data.dtype}")
    
    # Basic statistics
    print(f"\nBasic Statistics:")
    print(f"  Min value: {data.min():.3f}")
    print(f"  Max value: {data.max():.3f}")
    print(f"  Mean: {data.mean():.3f}")
    print(f"  Std: {data.std():.3f}")
    
    # Check for missing values (often -9999 in climate data)
    missing_mask = data == -9999
    missing_count = np.sum(missing_mask)
    print(f"\nMissing values (-9999): {missing_count} ({missing_count/data.size*100:.2f}%)")
    
    # Handle missing values
    print("\nHandling missing values...")
    data_clean = data.copy()
    data_clean[missing_mask] = np.nan
    
    # Get valid data statistics
    valid_data = data_clean[~np.isnan(data_clean)]
    print(f"Valid data points: {len(valid_data)} ({len(valid_data)/data.size*100:.2f}%)")
    print(f"Valid data range: {valid_data.min():.3f} to {valid_data.max():.3f}")
    print(f"Valid data mean: {valid_data.mean():.3f}")
    print(f"Valid data std: {valid_data.std():.3f}")
    
    # Assuming current shape is (171, 192240), we want (n_times, 50)
    # Let's reshape and subsample to get 50 dimensions
    n_times, total_features = data.shape
    print(f"\nReshaping from ({n_times}, {total_features}) to ({n_times}, 50)")
    
    # Strategy 1: Take every nth feature to get 50 dimensions
    step = total_features // 50
    indices = np.arange(0, total_features, step)[:50]
    data_50d = data_clean[:, indices]
    
    print(f"Selected indices: {indices[:10]}...{indices[-10:]} (showing first/last 10)")
    print(f"New shape: {data_50d.shape}")
    
    # Handle remaining NaN values
    # Forward fill then backward fill for each dimension
    for i in range(data_50d.shape[1]):
        series = data_50d[:, i]
        # Forward fill
        mask = ~np.isnan(series)
        if np.any(mask):
            series = pd.Series(series).ffill().bfill().values
            data_50d[:, i] = series
    
    # Final check
    nan_count = np.sum(np.isnan(data_50d))
    print(f"Remaining NaN values after processing: {nan_count}")
    
    if nan_count > 0:
        # Replace any remaining NaNs with column mean
        col_means = np.nanmean(data_50d, axis=0)
        for i in range(data_50d.shape[1]):
            mask = np.isnan(data_50d[:, i])
            data_50d[mask, i] = col_means[i]
    
    print(f"\nFinal processed data:")
    print(f"  Shape: {data_50d.shape}")
    print(f"  Range: {data_50d.min():.3f} to {data_50d.max():.3f}")
    print(f"  Mean: {data_50d.mean():.3f}")
    print(f"  Std: {data_50d.std():.3f}")
    print(f"  NaN count: {np.sum(np.isnan(data_50d))}")
    
    # Normalize the data (z-score)
    data_normalized = (data_50d - np.mean(data_50d, axis=0)) / np.std(data_50d, axis=0)
    print(f"\nAfter normalization:")
    print(f"  Range: {data_normalized.min():.3f} to {data_normalized.max():.3f}")
    print(f"  Mean: {data_normalized.mean():.6f}")
    print(f"  Std: {data_normalized.std():.3f}")
    
    # Plot some sample time series
    plt.figure(figsize=(15, 10))
    
    # Plot first 5 dimensions of original data
    plt.subplot(2, 2, 1)
    for i in range(min(5, data_50d.shape[1])):
        plt.plot(data_50d[:, i], label=f'Dim {i}', alpha=0.7)
    plt.title('Raw ERSST Data (First 5 Dimensions)')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot normalized data
    plt.subplot(2, 2, 2)
    for i in range(min(5, data_normalized.shape[1])):
        plt.plot(data_normalized[:, i], label=f'Dim {i}', alpha=0.7)
    plt.title('Normalized ERSST Data (First 5 Dimensions)')
    plt.xlabel('Time')
    plt.ylabel('Normalized Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Distribution of values
    plt.subplot(2, 2, 3)
    plt.hist(data_50d.flatten(), bins=50, alpha=0.7, density=True)
    plt.title('Distribution of Raw Values')
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.hist(data_normalized.flatten(), bins=50, alpha=0.7, density=True)
    plt.title('Distribution of Normalized Values')
    plt.xlabel('Normalized Value')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/minghao/workspace/climate_rebuttal/chimera/ersst_analysis.png', dpi=300, bbox_inches='tight')
    print("\nAnalysis plots saved as 'ersst_analysis.png'")
    
    # Save processed data
    np.save('/home/minghao/workspace/climate_rebuttal/chimera/ersst_processed_50d.npy', data_normalized)
    print("Processed data saved as 'ersst_processed_50d.npy'")
    
    # Additional analysis
    print(f"\nCorrelation analysis:")
    corr_matrix = np.corrcoef(data_normalized.T)
    print(f"  Average correlation: {np.mean(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]):.3f}")
    print(f"  Max correlation: {np.max(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]):.3f}")
    print(f"  Min correlation: {np.min(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]):.3f}")
    
    # Temporal analysis
    print(f"\nTemporal analysis:")
    # Calculate autocorrelation for first dimension
    def autocorr(x, max_lag=20):
        n = len(x)
        x = x - np.mean(x)
        autocorrs = []
        for lag in range(max_lag + 1):
            if lag == 0:
                autocorrs.append(1.0)
            else:
                c = np.corrcoef(x[:-lag], x[lag:])[0, 1] if lag < n else 0
                autocorrs.append(c)
        return autocorrs
    
    autocorrs = autocorr(data_normalized[:, 0])
    print(f"  Autocorrelation at lag 1: {autocorrs[1]:.3f}")
    print(f"  Autocorrelation at lag 5: {autocorrs[5]:.3f}")
    print(f"  Autocorrelation at lag 10: {autocorrs[10]:.3f}")
    
    return data_normalized

if __name__ == "__main__":
    processed_data = analyze_ersst_data()
    print(f"\nFinal output shape: {processed_data.shape}")
    print("Analysis complete!")