#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from large_scale_chimera import LargeScaleChimeraForecaster
import torch
from datetime import datetime

def analyze_large_scale_results():
    """Analyze the results from large-scale training"""
    
    print("Loading ERSST data and trained model...")
    data = np.load('../ersst_monthly_downscaled_50d.npy')
    
    # Normalize same as training
    data_mean = np.mean(data, axis=0, keepdims=True)
    data_std = np.std(data, axis=0, keepdims=True) + 1e-8
    data_norm = (data - data_mean) / data_std
    
    # Same split as training
    test_size = int(0.1 * len(data_norm))
    train_data = data_norm[:-test_size]
    test_data = data_norm[-test_size:]
    
    # Load trained model
    forecaster = LargeScaleChimeraForecaster(
        input_dim=50,
        d_model=128,
        d_state=64,
        num_layers=4,
        dropout=0.1
    )
    
    try:
        forecaster.model.load_state_dict(torch.load('best_chimera_model.pth'))
        print("Loaded trained model successfully")
    except:
        print("Could not load trained model, using random initialization")
        return
    
    # Generate multiple forecasts for analysis
    print("Generating forecasts for analysis...")
    
    forecast_horizons = [10, 20, 30, 50]
    results = {}
    
    for horizon in forecast_horizons:
        if horizon <= len(test_data):
            input_seq = train_data[-100:]
            forecasts = forecaster.predict(input_seq, horizon)
            actual = test_data[:horizon]
            
            mse = np.mean((forecasts - actual) ** 2)
            mae = np.mean(np.abs(forecasts - actual))
            
            results[horizon] = {
                'mse': mse,
                'mae': mae,
                'forecasts': forecasts,
                'actual': actual
            }
            
            print(f"Horizon {horizon:2d}: MSE={mse:.6f}, MAE={mae:.6f}")
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # Plot 1: MSE/MAE vs Forecast Horizon
    horizons = list(results.keys())
    mses = [results[h]['mse'] for h in horizons]
    maes = [results[h]['mae'] for h in horizons]
    
    axes[0, 0].plot(horizons, mses, 'bo-', label='MSE', linewidth=2)
    axes[0, 0].set_xlabel('Forecast Horizon')
    axes[0, 0].set_ylabel('MSE')
    axes[0, 0].set_title('MSE vs Forecast Horizon')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    axes[0, 1].plot(horizons, maes, 'ro-', label='MAE', linewidth=2)
    axes[0, 1].set_xlabel('Forecast Horizon')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].set_title('MAE vs Forecast Horizon')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Plot 2: Sample forecasts for different dimensions
    horizon = 20  # Use 20-step horizon
    if horizon in results:
        forecasts = results[horizon]['forecasts']
        actual = results[horizon]['actual']
        historical = train_data[-50:, :]
        
        # Plot first 4 dimensions
        for i in range(4):
            row = 1 + i // 2
            col = i % 2
            
            # Combine historical and forecast data
            hist_range = range(len(historical))
            forecast_range = range(len(historical), len(historical) + horizon)
            
            axes[row, col].plot(hist_range, historical[:, i], 'b-', 
                              label='Historical', alpha=0.7, linewidth=1)
            axes[row, col].plot(forecast_range, actual[:, i], 'g-', 
                              label='Actual', linewidth=2)
            axes[row, col].plot(forecast_range, forecasts[:, i], 'r--', 
                              label='Forecast', linewidth=2)
            
            axes[row, col].axvline(x=len(historical), color='gray', 
                                 linestyle=':', alpha=0.5)
            axes[row, col].set_title(f'ERSST Dimension {i+1}')
            axes[row, col].set_xlabel('Time Steps')
            axes[row, col].set_ylabel('Normalized SST')
            axes[row, col].legend()
            axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('large_scale_chimera_analysis.png', dpi=300, bbox_inches='tight')
    print("Analysis plot saved as 'large_scale_chimera_analysis.png'")
    
    # Per-dimension analysis
    if 20 in results:
        forecasts = results[20]['forecasts']
        actual = results[20]['actual']
        
        per_dim_mse = np.mean((forecasts - actual) ** 2, axis=0)
        per_dim_mae = np.mean(np.abs(forecasts - actual), axis=0)
        
        print(f"\nPer-dimension analysis (20-step forecast):")
        print(f"Best performing dimensions (MSE):")
        best_dims = np.argsort(per_dim_mse)[:5]
        for i, dim in enumerate(best_dims):
            print(f"  {i+1}. Dim {dim+1}: MSE={per_dim_mse[dim]:.6f}, MAE={per_dim_mae[dim]:.6f}")
        
        print(f"Worst performing dimensions (MSE):")
        worst_dims = np.argsort(per_dim_mse)[-5:]
        for i, dim in enumerate(worst_dims):
            print(f"  {i+1}. Dim {dim+1}: MSE={per_dim_mse[dim]:.6f}, MAE={per_dim_mae[dim]:.6f}")
    
    # Summary statistics
    print(f"\n" + "="*60)
    print("LARGE-SCALE CHIMERA SUMMARY")
    print("="*60)
    print(f"Dataset: Full ERSST ({data.shape[0]} timesteps, {data.shape[1]} dimensions)")
    print(f"Model: 410,546 parameters (128d hidden, 64d state, 4 layers)")
    print(f"Training: {len(train_data)} samples, Early stopping at epoch 28")
    print(f"Best validation MSE: 0.627100")
    print(f"\nForecast Performance:")
    for horizon in sorted(results.keys()):
        mse = results[horizon]['mse']
        mae = results[horizon]['mae']
        print(f"  {horizon:2d}-step: MSE={mse:.6f}, MAE={mae:.6f}")
    
    return results

if __name__ == "__main__":
    results = analyze_large_scale_results()