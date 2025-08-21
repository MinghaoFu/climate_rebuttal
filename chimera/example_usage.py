#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from chimera_model import ChimeraForecaster
import logging
from datetime import datetime

def load_ersst_data():
    """Load and normalize ERSST data"""
    print("Loading ERSST data...")
    data = np.load('../ersst_monthly_downscaled_50d.npy')
    print(f"Loaded ERSST data shape: {data.shape}")
    print(f"Data range: {data.min():.3f} to {data.max():.3f}")
    
    # Normalize the data (z-score)
    data_normalized = (data - np.mean(data, axis=0)) / np.std(data, axis=0)
    print(f"After normalization - range: {data_normalized.min():.3f} to {data_normalized.max():.3f}")
    
    return data_normalized

def calculate_metrics(predictions, targets):
    """Calculate MSE and MAE metrics"""
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    return mse, mae

def main():
    # Load ERSST data
    data = load_ersst_data()
    print(f"Data shape: {data.shape}")
    
    # Split data for training and testing
    train_size = int(0.8 * len(data))
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    print(f"Training data: {train_data.shape}")
    print(f"Test data: {test_data.shape}")
    
    # Setup logging
    log_file = f'chimera_ersst_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    
    print("Initializing Chimera forecaster...")
    forecaster = ChimeraForecaster(
        d_model=64,
        d_state=64,
        num_layers=3,
        learning_rate=1e-3,
        log_file=log_file
    )
    
    print("Training model...")
    forecaster.fit(train_data, epochs=100, batch_size=8)
    
    print("Generating forecasts...")
    input_seq = train_data[-100:]  
    forecast_steps = min(50, len(test_data))
    forecasts = forecaster.predict(input_seq, forecast_steps)
    
    print(f"Forecast shape: {forecasts.shape}")
    
    # Calculate metrics
    actual_test = test_data[:forecast_steps]
    mse, mae = calculate_metrics(forecasts, actual_test)
    
    # Log final metrics
    metrics_msg = f"Final Test Metrics - MSE: {mse:.6f}, MAE: {mae:.6f}"
    print(metrics_msg)
    
    # Write metrics to log file
    with open(log_file, 'a') as f:
        f.write(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {metrics_msg}\n")
    
    # Create visualization
    plt.figure(figsize=(15, 12))
    
    # Plot first 6 dimensions
    for i in range(min(6, data.shape[1])):
        plt.subplot(3, 2, i+1)
        
        # Show last 200 training points + forecast period
        historical = train_data[-200:, i]
        actual_future = test_data[:forecast_steps, i]
        
        # Plot historical and actual future
        hist_range = range(len(historical))
        future_range = range(len(historical), len(historical) + len(actual_future))
        
        plt.plot(hist_range, historical, 'b-', label='Historical', alpha=0.7)
        plt.plot(future_range, actual_future, 'g-', label='Actual', alpha=0.7)
        plt.plot(future_range, forecasts[:, i], 'r--', label='Forecast', linewidth=2)
        
        plt.axvline(x=len(historical), color='gray', linestyle=':', alpha=0.5)
        plt.title(f'ERSST Dimension {i+1} - Forecasting')
        plt.xlabel('Time Steps')
        plt.ylabel('Normalized SST')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ersst_forecast_results.png', dpi=300, bbox_inches='tight')
    print("Forecast plot saved as 'ersst_forecast_results.png'")
    
    print(f"\nResults logged to: {log_file}")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")

if __name__ == "__main__":
    main()